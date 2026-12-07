import time

from statistics import median

from .wardrobe import wardrobe, item1, item2

from .outfit_search import (
    exhaustive_search,
    beam_search
)

from .outfit_scoring import (
    reset_cache,
    get_cache_stats
)

from .versatility import calculate_versatility


# ----- 10.7 Benchmark Search ----- (12/3/26)
def benchmark_search(search_function, wardrobe, repetitions=20, **kwargs):

    if type(repetitions) is not int or repetitions < 1:
        raise ValueError("Repetitions must be a positive integer")

    execution_times = []

    for _ in range(repetitions):
        reset_cache()

        start_time = time.perf_counter()

        results = search_function(wardrobe, **kwargs)

        end_time = time.perf_counter()

        execution_time = (end_time - start_time) * 1000

        execution_times.append(execution_time)

        # Separate Runm to collect search stats

    reset_cache()

    search_stats ={}

    results = search_function(wardrobe, stats=search_stats, **kwargs)

    cache_statistics = get_cache_stats()

    best_score = (
        results[0]["score"]
        if results
        else 0.0
    )

    return {
        "execution_time_ms": median(execution_times),
        "results_count": len(results),
        "best_score": best_score,
        "search_stats": search_stats,
        "cache_stats": cache_statistics,
        "results": results
    }

# ---- 10.8 Measuring Quality of Solution -----
def calculate_search_quality(optimal_score, search_score):
    optimality_gap = optimal_score - search_score

    if optimal_score == 0:
        quality = (
            100.0
            if search_score == 0
            else 0.0
        )

    else:

        quality = (search_score / optimal_score) * 100


    return {
        "quality_percentage": quality,
        "optimality_gap": optimality_gap
    }

# ---- Helper Function to retrieve Outfits 10.9 (12/3/26) ----
def get_outfit_key(outfit):

    return tuple(sorted(
        item["item_id"]
        for item in outfit
    ))

# --- 10.9.2 ---- (12/3/26)
def calculate_recall_at_k(exhaustive_results, search_results, top_k=3):

    if type(top_k) is not int or top_k < 1:
        raise ValueError("Top-K must be a positive integer")

    # Consistent ranking in case of tied scores
    def ranking_key(result):
        return (
            -result["score"],
            get_outfit_key(result["outfit"])
        )

    exhaustive_ranked = sorted(
        exhaustive_results,
        key=ranking_key
    )

    search_ranked = sorted(
        search_results,
        key=ranking_key
    )

    exhaustive_top = {
        get_outfit_key(result["outfit"])
        for result in exhaustive_ranked[:top_k]
    }

    search_top = {
        get_outfit_key(result["outfit"])
        for result in search_ranked[:top_k]
    }

    if not exhaustive_top:
        return 0.0

    matching_outfits = (
        exhaustive_top & search_top
    )

    recall = (
        len(matching_outfits) / len(exhaustive_top)
    ) * 100

    return recall



# ----- 10.10 Running Beam Width Experiment ---- (12/3/26)
def evaluate_beam_widths(wardrobe):

    exhaustive_benchmark = benchmark_search(
        exhaustive_search,
        wardrobe
    )

    if not exhaustive_benchmark["results"]:

        print("No valid outfits available.")

        return

    optimal_score = exhaustive_benchmark["best_score"]

    print("\n---- Exhaustive Search Baseline ----")

    print(
        f"Execution time: "
        f"{exhaustive_benchmark['execution_time_ms']:.6f} ms"
    )

    print(f"Optimal score: {optimal_score:.4f}")

    print(
        f"Search statistics: "
        f"{exhaustive_benchmark['search_stats']}"
    )

    print(
        f"Cache statistics: "
        f"{exhaustive_benchmark['cache_stats']}"
    )

    beam_widths = [1, 2, 4, 8]

    for width in beam_widths:

        benchmark = benchmark_search(
            beam_search,
            wardrobe,
            beam_width=width
        )

        quality = calculate_search_quality(
            optimal_score,
            benchmark["best_score"]
        )

        recall = calculate_recall_at_k(
            exhaustive_benchmark["results"],
            benchmark["results"],
            top_k=3
        )

        print(f"\n---- Beam Width: {width} ----")

        print(
            f"Execution time: "
            f"{benchmark['execution_time_ms']:.6f} ms"
        )

        print(
            f"Best score: "
            f"{benchmark['best_score']:.4f}"
        )

        print(
            f"Solution quality: "
            f"{quality['quality_percentage']:.2f}%"
        )

        print(
            f"Optimality gap: "
            f"{quality['optimality_gap']:.4f}"
        )

        print(f"Recall@3: {recall:.2f}%")

        print(
            f"Search statistics: "
            f"{benchmark['search_stats']}"
        )

        print(
            f"Cache statistics: "
            f"{benchmark['cache_stats']}"
        )

# ---- 10.11 Evaluating Versatility Thresholds ---- 12/3/26
def evaluate_versatility_thresholds(wardrobe, candidate_items):
    thresholds = [
        0.50,
        0.60,
        0.70,
        0.75,
        0.80,
        0.85,
        0.90,
        0.95
    ]

    print("\n---- Versatility Threshold Evaluation ----")

    for threshold in thresholds:

        print(f"\nThreshold: {threshold:.2f}")

        for candidate in candidate_items:
            result = calculate_versatility(
                wardrobe,
                candidate,
                threshold
            )

            print(
                f"{candidate['title']}: "
                f"{result['versatility_score']:.2f}% "
                f"({result['compatible_count']}/"
                f"{result['total_outfits']} outfits)"
            )

# ---- Testing: Evaluations -----
def test_evaluation():

    # Test 1: Exhaustive search statistics
    stats = {}

    exhaustive_results = exhaustive_search(
        wardrobe,
        stats=stats
    )


    assert stats["generated_states"] == 15
    assert stats["expanded_states"] == 7
    assert stats["complete_evaluations"] == 8
    assert stats["pruned_states"] == 0

    # Test 2: Beam search statistics
    stats = {}

    beam_results = beam_search(
        wardrobe,
        beam_width=2,
        stats=stats
    )

    assert stats["generated_states"] == 11
    assert stats["expanded_states"] == 5
    assert stats["complete_evaluations"] == 4
    assert stats["pruned_states"] == 4

    # Test 3: Optimal solution quality
    quality = calculate_search_quality(
        0.90,
        0.90
    )

    assert quality["quality_percentage"] == 100.0

    # Test 4: Suboptimal solution quality
    quality = calculate_search_quality(
        0.90,
        0.85
    )

    assert abs(
        quality["optimality_gap"] - 0.05
    ) < 1e-9

    # Test 5: Perfect recall
    recall = calculate_recall_at_k(
        exhaustive_results,
        exhaustive_results,
        top_k=3
    )

    assert recall == 100.0

    # Test 6: Beam search recall
    recall = calculate_recall_at_k(
        exhaustive_results,
        beam_results,
        top_k=3
    )

    assert abs(
        recall - (2 / 3) * 100
    ) < 1e-9

    # Test 7: Empty search results
    recall = calculate_recall_at_k(
        exhaustive_results,
        [],
        top_k=3
    )

    assert recall == 0.0

    # Test 8: Benchmark execution
    benchmark = benchmark_search(
        exhaustive_search,
        wardrobe,
        repetitions=3
    )

    assert benchmark["execution_time_ms"] >= 0
    assert benchmark["results_count"] == 8
    assert benchmark["cache_stats"]["misses"] == 12

    print("All evaluation tests passed!")


def main():
    test_evaluation()

    evaluate_beam_widths(wardrobe)

    evaluate_versatility_thresholds(
        wardrobe,
        [item1, item2]
    )


if __name__ == "__main__":
    main()
