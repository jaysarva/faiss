import argparse
import json
import time

import faiss
import numpy as np

try:
    from faiss.contrib.datasets_fb import DatasetSIFT1M
except ImportError:
    from faiss.contrib.datasets import DatasetSIFT1M


def schedule_to_list(dims, bits):
    return [{"dims": int(d), "bits": int(b)} for d, b in zip(dims, bits)]


def default_schedule(d):
    dims = []
    bits = []

    candidates = [max(1, d // 8), max(1, d // 4), max(1, d // 2), d]
    candidate_bits = [1, 1, 4, 32]

    prev = 0
    for dim, bit in zip(candidates, candidate_bits):
        if dim <= prev and dim != d:
            continue
        if dims and dims[-1] == d and bit == 32:
            continue
        dims.append(dim)
        bits.append(bit)
        prev = dim

    if dims[-1] != d or bits[-1] != 32:
        dims.append(d)
        bits.append(32)

    return dims, bits


def evaluate(index, xq, gt, k, ef_values, name):
    results = []
    for ef in ef_values:
        index.hnsw.efSearch = ef
        index.search(xq[:100], k)

        t0 = time.time()
        distances, labels = index.search(xq, k)
        t1 = time.time()

        recall_at_1 = (labels == gt[:, :1]).sum() / float(len(xq))
        missing_rate = (labels == -1).sum() / float(labels.size)
        ms_per_query = (t1 - t0) * 1000.0 / len(xq)

        result = {
            "efSearch": int(ef),
            "recall_at_1": float(recall_at_1),
            "missing_rate": float(missing_rate),
            "ms_per_query": float(ms_per_query),
            "qps": float(1000.0 / ms_per_query),
            "distances": distances,
            "labels": labels,
        }
        results.append(result)

        print(
            f"{name:>18} efSearch={ef:3d} "
            f"R@1={recall_at_1:.4f} missing={missing_rate:.4f} "
            f"ms/q={ms_per_query:.3f}"
        )

    return results


def compare_runs(reference, candidate):
    comparisons = []
    for ref, cand in zip(reference, candidate):
        comparisons.append(
            {
                "efSearch": ref["efSearch"],
                "recall_match": abs(ref["recall_at_1"] - cand["recall_at_1"]) < 1e-12,
                "labels_match": bool(np.array_equal(ref["labels"], cand["labels"])),
                "distances_match": bool(
                    np.allclose(ref["distances"], cand["distances"], rtol=0, atol=1e-6)
                ),
                "recall_delta": float(cand["recall_at_1"] - ref["recall_at_1"]),
            }
        )
    return comparisons


def min_ef_with_recall(results, target):
    for result in results:
        if result["recall_at_1"] >= target:
            return result["efSearch"]
    return None


def strip_arrays(results):
    stripped = []
    for result in results:
        result = dict(result)
        result.pop("labels", None)
        result.pop("distances", None)
        stripped.append(result)
    return stripped


def summarize_rotation_choice(shared_summary, independent_summary):
    shared_ef = shared_summary["min_ef_recall_ge_0_99"]
    independent_ef = independent_summary["min_ef_recall_ge_0_99"]

    if shared_ef is not None and (
        independent_ef is None or shared_ef < independent_ef
    ):
        winner = "shared_prefix"
    elif independent_ef is not None and (
        shared_ef is None or independent_ef < shared_ef
    ):
        winner = "independent_per_stage"
    else:
        shared_best = max(shared_summary["results"], key=lambda item: item["recall_at_1"])
        independent_best = max(
            independent_summary["results"], key=lambda item: item["recall_at_1"]
        )
        if shared_best["recall_at_1"] > independent_best["recall_at_1"] + 1e-6:
            winner = "shared_prefix"
        elif independent_best["recall_at_1"] > shared_best["recall_at_1"] + 1e-6:
            winner = "independent_per_stage"
        elif shared_summary["bytes_per_vector"] < independent_summary["bytes_per_vector"]:
            winner = "shared_prefix"
        else:
            winner = "independent_per_stage"

    if winner == "shared_prefix":
        conclusion = (
            "Shared-prefix rotation reuses binary prefixes across early stages, "
            "so it is the default Phase 1 choice when recall is tied or better."
        )
    else:
        conclusion = (
            "Independent per-stage rotation is the default Phase 1 choice only if "
            "it reaches the recall target at a lower efSearch or has a clear recall win."
        )

    return {"winner": winner, "conclusion": conclusion}


def configure_exact_schedule(index, d):
    index.clear_schedule()
    index.add_stage(d, 32)


def configure_default_schedule(index, d, shared_rotation):
    index.set_shared_rotation(shared_rotation)
    index.set_default_schedule()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--k", type=int, default=1)
    parser.add_argument(
        "--max-queries",
        type=int,
        default=0,
        help="If > 0, benchmark only the first N SIFT1M queries",
    )
    parser.add_argument(
        "--efs",
        type=int,
        nargs="+",
        default=[16, 32, 64, 128, 256],
    )
    parser.add_argument("--output-json", type=str, default="")
    args = parser.parse_args()

    print("load data")
    ds = DatasetSIFT1M()
    xq = ds.get_queries()
    xb = ds.get_database()
    gt = ds.get_groundtruth()

    if args.max_queries > 0:
        xq = xq[: args.max_queries]
        gt = gt[: args.max_queries]

    nq, d = xq.shape
    default_dims, default_bits = default_schedule(d)

    summary = {
        "dataset": "SIFT1M",
        "dimension": int(d),
        "queries": int(nq),
        "k": int(args.k),
        "ef_values": [int(ef) for ef in args.efs],
        "default_schedule": schedule_to_list(default_dims, default_bits),
    }

    print("build IndexHNSW2DRC")
    twodrc = faiss.IndexHNSW2DRC(d, 32)
    twodrc.hnsw.efConstruction = 40
    t0 = time.time()
    twodrc.add(xb)
    t1 = time.time()
    summary["twodrc_build_s"] = t1 - t0

    print("evaluate exact schedule on the shared HNSW graph")
    configure_exact_schedule(twodrc, d)
    twodrc.hnsw.is_2drc = False
    vanilla_results = evaluate(twodrc, xq, gt, args.k, args.efs, "same_graph_vanilla")
    twodrc.hnsw.is_2drc = True
    exact_results = evaluate(twodrc, xq, gt, args.k, args.efs, "2drc_exact")
    exact_compare = compare_runs(vanilla_results, exact_results)
    summary["same_graph_vanilla"] = strip_arrays(vanilla_results)
    summary["exact_schedule"] = {
        "schedule": [{"dims": int(d), "bits": 32}],
        "results": strip_arrays(exact_results),
        "comparison_to_same_graph_vanilla": exact_compare,
        "all_recalls_match": all(item["recall_match"] for item in exact_compare),
        "all_labels_match": all(item["labels_match"] for item in exact_compare),
        "all_distances_match": all(item["distances_match"] for item in exact_compare),
    }

    print("evaluate 2DRC default shared-prefix rotation")
    configure_default_schedule(twodrc, d, True)
    shared_results = evaluate(twodrc, xq, gt, args.k, args.efs, "2drc_shared")
    shared_bytes = (
        twodrc.staged_code_size_bytes() + twodrc.staged_scalar_size_bytes()
    ) / float(xb.shape[0])
    summary["default_shared"] = {
        "rotation_mode": "shared_prefix",
        "results": strip_arrays(shared_results),
        "bytes_per_vector": float(shared_bytes),
        "min_ef_recall_ge_0_99": min_ef_with_recall(shared_results, 0.99),
    }

    print("evaluate 2DRC default independent per-stage rotation")
    configure_default_schedule(twodrc, d, False)
    independent_results = evaluate(
        twodrc, xq, gt, args.k, args.efs, "2drc_indep"
    )
    independent_bytes = (
        twodrc.staged_code_size_bytes() + twodrc.staged_scalar_size_bytes()
    ) / float(xb.shape[0])
    summary["default_independent"] = {
        "rotation_mode": "independent_per_stage",
        "results": strip_arrays(independent_results),
        "bytes_per_vector": float(independent_bytes),
        "min_ef_recall_ge_0_99": min_ef_with_recall(independent_results, 0.99),
    }

    summary["shared_vs_independent"] = []
    for shared, independent in zip(shared_results, independent_results):
        summary["shared_vs_independent"].append(
            {
                "efSearch": shared["efSearch"],
                "recall_delta_shared_minus_independent": float(
                    shared["recall_at_1"] - independent["recall_at_1"]
                ),
                "ms_per_query_delta_shared_minus_independent": float(
                    shared["ms_per_query"] - independent["ms_per_query"]
                ),
            }
        )

    summary["acceptance"] = {
        "exact_schedule_matches_vanilla": (
            summary["exact_schedule"]["all_recalls_match"]
            and summary["exact_schedule"]["all_labels_match"]
            and summary["exact_schedule"]["all_distances_match"]
        ),
        "shared_reaches_recall_ge_0_99_at_reasonable_ef": (
            summary["default_shared"]["min_ef_recall_ge_0_99"] is not None
            and summary["default_shared"]["min_ef_recall_ge_0_99"] <= 128
        ),
        "independent_reaches_recall_ge_0_99_at_reasonable_ef": (
            summary["default_independent"]["min_ef_recall_ge_0_99"] is not None
            and summary["default_independent"]["min_ef_recall_ge_0_99"] <= 128
        ),
    }
    summary["rotation_recommendation"] = summarize_rotation_choice(
        summary["default_shared"], summary["default_independent"]
    )

    print("summary")
    print(json.dumps(summary, indent=2))

    if args.output_json:
        with open(args.output_json, "w", encoding="utf-8") as handle:
            json.dump(summary, handle, indent=2)


if __name__ == "__main__":
    main()
