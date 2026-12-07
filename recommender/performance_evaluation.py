import time
import csv
from statistics import median
from pathlib import Path
from .dataset_loader import load_real_wardrobe
from .wardrobe_simulator import create_simulated_wardrobe
from .outfit_search import (
    exhaustive_search,
    beam_search
)
from .outfit_scoring import (
    set_compatibility_mode,
    get_compatibility_mode,
    reset_cache,
    get_cache_stats,
    precompute_wardrobe_compatibilities
)
from .evaluation import (
    calculate_search_quality,
    calculate_recall_at_k
)

# ---- Performance Benchmark ---- 12/6/26
def benchmark_prediction_strategy(search_function, wardrobe, use_batch=False, batch_size=256, repetitions=5, **kwargs):
    if type(repetitions) is not int or repetitions < 1:
        raise ValueError(
            "Repetitions must be a positive integer"
        )

    total_times = []
    precompute_times = []
    search_times = []

    for _ in range(repetitions):

        reset_cache()

        precomputed_pairs = 0
        search_stats = {}

        start_time = time.perf_counter()

        if use_batch:
            precomputed_pairs = (
                precompute_wardrobe_compatibilities(
                    wardrobe,
                    batch_size=batch_size
                )
            )

        search_start = time.perf_counter()

        results = search_function(
            wardrobe,
            stats=search_stats,
            **kwargs
        )

        end_time = time.perf_counter()

        total_times.append(
            (end_time - start_time) * 1000
        )

        precompute_times.append(
            (search_start - start_time) * 1000
            if use_batch else 0.0
        )

        search_times.append(
            (end_time - search_start) * 1000
        )

        cache_stats = get_cache_stats()

    best_score = (
        results[0]["score"] if results else 0.0
    )

    individual_predictions = cache_stats["misses"]

    batch_calls = (
        (precomputed_pairs + batch_size - 1)
        // batch_size
        if use_batch else 0
    )

    return {
        "total_time_ms": median(total_times),
        "precompute_time_ms": median(precompute_times),
        "search_time_ms": median(search_times),
        "best_score": best_score,
        "precomputed_pairs": precomputed_pairs,
        "individual_predictions": individual_predictions,
        "total_predicted_pairs": (
                precomputed_pairs + individual_predictions
        ),
        "batch_calls": batch_calls,
        "total_model_calls": (
                batch_calls + individual_predictions
        ),
        "search_stats": search_stats,
        "cache_stats": cache_stats,
        "results": results
    }

# ----- Four-way Comparison ---- 12/6/26
def compare_prediction_strategies(
        wardrobe,
        beam_width=10,
        top_k=3,
        batch_size=256,
        repetitions=5):

    configurations = [
        (
            "Exhaustive Individual",
            exhaustive_search,
            False,
            {}
        ),
        (
            "Beam Individual",
            beam_search,
            False,
            {"beam_width": beam_width}
        ),
        (
            "Exhaustive Batch",
            exhaustive_search,
            True,
            {}
        ),
        (
            "Beam Batch",
            beam_search,
            True,
            {"beam_width": beam_width}
        )
    ]

    benchmarks = {}

    for name, search_function, use_batch, kwargs in configurations:

        print(f"\nRunning: {name}")

        benchmarks[name] = benchmark_prediction_strategy(
            search_function,
            wardrobe,
            use_batch=use_batch,
            batch_size=batch_size,
            repetitions=repetitions,
            **kwargs
        )

    baseline = benchmarks["Exhaustive Individual"]

    baseline_score = baseline["best_score"]

    baseline_results = baseline["results"]

    baseline_time = baseline["total_time_ms"]

    experiment_results = []

    for name, benchmark in benchmarks.items():

        quality = calculate_search_quality(
            baseline_score,
            benchmark["best_score"]
        )

        recall = calculate_recall_at_k(
            baseline_results,
            benchmark["results"],
            top_k=top_k
        )

        execution_time = benchmark["total_time_ms"]

        speedup = (
            baseline_time / execution_time
            if execution_time > 0 else 0.0
        )

        result = {
            "wardrobe_size": len(wardrobe),
            "method": name,
            "beam_width": (
                beam_width if name.startswith("Beam")
                else None
            ),
            "batch_size": batch_size,
            "repetitions": repetitions,
            "top_k": top_k,
            "total_time_ms": execution_time,
            "precompute_time_ms": (
                benchmark["precompute_time_ms"]
            ),
            "search_time_ms": benchmark["search_time_ms"],
            "speedup": speedup,
            "best_score": benchmark["best_score"],
            "solution_quality": quality["quality_percentage"],
            "optimality_gap": quality["optimality_gap"],
            "recall_at_k": recall,
            "generated_states": (
                benchmark["search_stats"]["generated_states"]
            ),
            "expanded_states": (
                benchmark["search_stats"]["expanded_states"]
            ),
            "complete_evaluations": (
                benchmark["search_stats"]["complete_evaluations"]
            ),
            "pruned_states": (
                benchmark["search_stats"]["pruned_states"]
            ),
            "predicted_pairs": (
                benchmark["total_predicted_pairs"]
            ),
            "model_calls": benchmark["total_model_calls"],
            "batch_calls": benchmark["batch_calls"],
            "cache_hits": benchmark["cache_stats"]["hits"],
            "cache_misses": benchmark["cache_stats"]["misses"]
        }

        experiment_results.append(result)

    return experiment_results

# ---- Evaluationg Scalability ----- 12/6/26
def evaluate_scalability(
        clothing_items,
        category_sizes=(5, 10, 20, 30),
        beam_width=10,
        repetitions=5):

    all_results = []

    for size in category_sizes:

        wardrobe = create_simulated_wardrobe(
            clothing_items,
            tops=size,
            bottoms=size,
            shoes=size,
            seed=42
        )

        print("\n" + "=" * 60)

        print(f"Wardrobe size: {len(wardrobe)}")

        print(f"Items per category: {size}")

        print(f"Possible outfits: {size ** 3}")

        results = compare_prediction_strategies(
            wardrobe,
            beam_width=beam_width,
            top_k=3,
            batch_size=256,
            repetitions=repetitions
        )

        for result in results:

            print(f"\nMethod: {result['method']}")

            print(
                f"Execution time: "
                f"{result['total_time_ms']:.4f} ms"
            )

            print(
                f"Precomputation time: "
                f"{result['precompute_time_ms']:.4f} ms"
            )

            print(
                f"Speedup: "
                f"{result['speedup']:.2f}x"
            )

            print(
                f"Best score: "
                f"{result['best_score']:.4f}"
            )

            print(
                f"Solution quality: "
                f"{result['solution_quality']:.2f}%"
            )

            print(
                f"Recall@3: "
                f"{result['recall_at_k']:.2f}%"
            )

            print(
                f"Complete evaluations: "
                f"{result['complete_evaluations']}"
            )

            print(
                f"Predicted pairs: "
                f"{result['predicted_pairs']}"
            )

            print(
                f"Model calls: "
                f"{result['model_calls']}"
            )

        all_results.extend(results)

    return all_results

# ----- Saving Experimental Data ----- 12/6/26
def save_experimental_results(
        results,
        filename="performance_results.csv"):

    if not results:
        raise ValueError("No experimental results to save")

    project_root = Path(__file__).resolve().parent.parent

    results_directory = project_root / "results"

    results_directory.mkdir(
        parents=True,
        exist_ok=True
    )

    output_path = results_directory / filename

    with open(
            output_path,
            "w",
            newline="",
            encoding="utf-8") as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(results[0].keys())
        )

        writer.writeheader()

        writer.writerows(results)

    print(f"\nResults saved to: {output_path}")

    return output_path

# ----- Implementing Beam Width Experiment ---- 12/6/26
def evaluate_beam_width_tradeoff(clothing_items, items_per_category=30, beam_widths=(5, 10, 20, 30, 50, 100), repetitions=5):
    wardrobe = create_simulated_wardrobe(
        clothing_items,
        tops=items_per_category,
        bottoms=items_per_category,
        shoes=items_per_category,
        seed=42
    )

    print("\n---- Beam Width Trade-off ----")

    print(f"Wardrobe size: {len(wardrobe)}")

    baseline = benchmark_prediction_strategy(
        exhaustive_search,
        wardrobe,
        use_batch=True,
        repetitions=repetitions
    )

    baseline_score = baseline["best_score"]

    baseline_results = baseline["results"]

    baseline_time = baseline["total_time_ms"]

    print(f"Optimal score: {baseline_score:.4f}")

    print(
        f"Exhaustive batch time: "
        f"{baseline_time:.4f} ms"
    )

    experiment_results = []

    for width in beam_widths:
        benchmark = benchmark_prediction_strategy(
            beam_search,
            wardrobe,
            use_batch=True,
            batch_size=256,
            repetitions=repetitions,
            beam_width=width
        )

        quality = calculate_search_quality(
            baseline_score,
            benchmark["best_score"]
        )

        recall = calculate_recall_at_k(
            baseline_results,
            benchmark["results"],
            top_k=3
        )

        execution_time = benchmark["total_time_ms"]

        complete_evaluations = benchmark[
            "search_stats"
        ]["complete_evaluations"]

        reduction = (
                            1 - complete_evaluations /
                            (items_per_category ** 3)
                    ) * 100

        result = {
            "wardrobe_size": len(wardrobe),
            "beam_width": width,
            "execution_time_ms": execution_time,
            "best_score": benchmark["best_score"],
            "solution_quality": quality[
                "quality_percentage"
            ],
            "optimality_gap": quality[
                "optimality_gap"
            ],
            "recall_at_3": recall,
            "complete_evaluations": complete_evaluations,
            "evaluation_reduction": reduction,
            "speedup": baseline_time / execution_time
        }

        experiment_results.append(result)

        print(f"\nBeam width: {width}")

        print(
            f"Execution time: "
            f"{execution_time:.4f} ms"
        )

        print(
            f"Best score: "
            f"{result['best_score']:.4f}"
        )

        print(
            f"Solution quality: "
            f"{result['solution_quality']:.2f}%"
        )

        print(f"Recall@3: {recall:.2f}%")

        print(
            f"Complete evaluations: "
            f"{complete_evaluations}"
        )

        print(
            f"Evaluation reduction: "
            f"{reduction:.2f}%"
        )

        print(
            f"Speedup: "
            f"{result['speedup']:.2f}x"
        )

    return experiment_results




# Testing: Performance Evaluation ---- 12/6/26
def test_performance_evaluation(wardrobe):

    results = compare_prediction_strategies(
        wardrobe,
        beam_width=10,
        top_k=3,
        repetitions=1
    )

    # Test 1: Four experimental approaches
    assert len(results) == 4

    indexed = {
        result["method"]: result
        for result in results
    }

    exhaustive_individual = indexed[
        "Exhaustive Individual"
    ]

    exhaustive_batch = indexed[
        "Exhaustive Batch"
    ]

    beam_individual = indexed[
        "Beam Individual"
    ]

    beam_batch = indexed[
        "Beam Batch"
    ]

    # Test 2: Exhaustive search evaluates 125 outfits
    assert exhaustive_individual[
        "complete_evaluations"
    ] == 125

    assert exhaustive_batch[
        "complete_evaluations"
    ] == 125

    # Test 3: Beam search evaluates 50 outfits
    assert beam_individual[
        "complete_evaluations"
    ] == 50

    assert beam_batch[
        "complete_evaluations"
    ] == 50

    # Test 4: Individual exhaustive predictions
    assert exhaustive_individual[
        "model_calls"
    ] == 75

    # Test 5: Batch exhaustive predictions
    assert exhaustive_batch[
        "model_calls"
    ] == 1

    assert exhaustive_batch[
        "predicted_pairs"
    ] == 75

    # Test 6: Batch exhaustive scores match
    assert abs(
        exhaustive_individual["best_score"]
        - exhaustive_batch["best_score"]
    ) < 1e-6

    # Test 7: Beam cannot exceed optimal score
    for result in (beam_individual, beam_batch):

        assert (
            result["best_score"]
            <= exhaustive_individual["best_score"] + 1e-6
        )

    # Test 8: Valid execution times
    for result in results:

        assert result["total_time_ms"] >= 0

        assert result["search_time_ms"] >= 0

        assert result["precompute_time_ms"] >= 0

    print("\nAll performance evaluation tests passed!")



def main():
    clothing_items = load_real_wardrobe(
        verbose=False
    )

    wardrobe = create_simulated_wardrobe(
        clothing_items,
        tops=5,
        bottoms=5,
        shoes=5,
        seed=42
    )

    previous_mode = get_compatibility_mode()

    set_compatibility_mode("ml")

    try:

        print("\n---- Performance Evaluation ----")

        # Warm up the model before timing experiments
        reset_cache()

        precompute_wardrobe_compatibilities(
            wardrobe
        )

        reset_cache()

        test_performance_evaluation(
            wardrobe
        )

        results = evaluate_scalability(
            clothing_items,
            category_sizes=(5, 10, 20, 30),
            beam_width=10,
            repetitions=5
        )

        save_experimental_results(
            results
        )

        # Changes made with Evaluating Beam Width Tradeoff in Mind
        beam_width_results = evaluate_beam_width_tradeoff(
            clothing_items,
            items_per_category=30,
            beam_widths=(5, 10, 20, 30, 50, 100),
            repetitions=5
        )

        save_experimental_results(
            beam_width_results,
            filename="beam_width_results.csv"
        )

    finally:

        reset_cache()

        set_compatibility_mode(previous_mode)


if __name__ == "__main__":
    main()

