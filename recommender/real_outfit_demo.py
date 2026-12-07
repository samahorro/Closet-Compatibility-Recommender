from .dataset_loader import load_real_wardrobe
from .wardrobe_simulator import create_simulated_wardrobe
from .wardrobe import display_outfit
from .constraints import is_complete_outfit
from .outfit_search import (
    exhaustive_search,
    beam_search,
    recommend_outfits
)
from .outfit_scoring import (
    set_compatibility_mode,
    reset_cache,
    get_cache_stats
)
from .evaluation import (
    benchmark_search,
    calculate_search_quality,
    calculate_recall_at_k
)

def display_recommendations(results, title, top_k=3):

    print(f"\n ----- {title} ----")

    if not results:

        print("No valid outfits found.")

        return

    for rank, result in enumerate(results[:top_k], start=1):
        print(f"\n ------ Outfit #{rank} ----")

        display_outfit(result["outfit"])

        print(
            f"Compatibility score: "
            f"{result['score']:.4f}:"
        )


def compare_real_searches(wardrobe, beam_width=10, top_k=3):

    exhaustive_benchmark = benchmark_search(
        exhaustive_search,
        wardrobe,
        repetitions=3
    )

    beam_benchmark = benchmark_search(
        beam_search,
        wardrobe,
        repetitions=3,
        beam_width=beam_width
    )

    exhaustive_results = exhaustive_benchmark[
        "results"
    ]

    beam_results = beam_benchmark[
        "results"
    ]

    quality = calculate_search_quality(
        exhaustive_benchmark["best_score"],
        beam_benchmark["best_score"]
    )

    recall = calculate_recall_at_k(
        exhaustive_results,
        beam_results,
        top_k=top_k
    )

    print("\n----- Real Search Comparison ----")

    print(
        f"Exhaustive search time:"
        f"{exhaustive_benchmark['execution_time_ms']:.4f}; ms"
    )

    print(
        f"Beam search time:"
        f"{beam_benchmark['execution_time_ms']:.4f} ms"
    )

    print(
        f"\nOptimal outfit score: "
        f"{exhaustive_benchmark['best_score']:.4f}"
    )

    print(f"Beam search best score: "
          f"{beam_benchmark['best_score']:.4f}")

    print(
        f"Solution quality: "
        f"{quality['quality_percentage']:.2f}%"
    )

    print(
        f"Optimality gap: "
        f"{quality['optimality_gap']:.6f}"
    )

    print(f"Recall@{top_k}: {recall:.2f}%")

    print("\nExhaustive search statistics:")

    print(exhaustive_benchmark["search_stats"])

    print("\nBeam search statistics:")

    print(beam_benchmark["search_stats"])

    print("\nExhaustive cache statistics:")

    print(exhaustive_benchmark["cache_stats"])

    print("\nBeam cache statistics:")

    print(beam_benchmark["cache_stats"])

    display_recommendations(
        exhaustive_results,
        title="Exhaustive Search Recommendations",
        top_k=top_k
    )

    display_recommendations(
        beam_results,
        title="Beam Search Recommendations",
        top_k=top_k
    )


def test_real_recommendations(wardrobe):
    reset_cache()

    exhaustive_results = exhaustive_search(
        wardrobe
    )

    # Test 1: Correct number of possible outfits
    assert len(exhaustive_results) == 125

    # Test 2: Every outfit satisfies constraints
    for result in exhaustive_results:
        assert is_complete_outfit(
            result["outfit"]
        )

    # Test 3: Every score is within valid range
    for result in exhaustive_results:
        assert 0.0 <= result["score"] <= 1.0

    # Test 4: Results are correctly ranked
    for i in range(len(exhaustive_results) - 1):
        assert (
                exhaustive_results[i]["score"]
                >= exhaustive_results[i + 1]["score"]
        )

    # Test 5: No duplicate outfits
    unique_outfits = set()

    for result in exhaustive_results:
        outfit_key = tuple(sorted(
            item["item_id"]
            for item in result["outfit"]
        ))

        unique_outfits.add(outfit_key)

    assert len(unique_outfits) == 125

    # Test 6: Generate Top-K recommendations
    reset_cache()

    recommendations = recommend_outfits(
        wardrobe,
        top_k=3,
        beam_width=10,
        method="beam"
    )

    assert len(recommendations) == 3

    # Test 7: Every recommendation is valid
    for result in recommendations:
        assert is_complete_outfit(
            result["outfit"]
        )

        assert 0.0 <= result["score"] <= 1.0

    # Test 8: Recommendations are correctly ranked
    for i in range(len(recommendations) - 1):
        assert (
                recommendations[i]["score"]
                >= recommendations[i + 1]["score"]
        )

    # Test 9: Beam search cannot exceed optimal score
    assert (
            recommendations[0]["score"]
            <= exhaustive_results[0]["score"] + 1e-9
    )

    # Test 10: Wide beam matches exhaustive search
    wide_results = beam_search(
        wardrobe,
        beam_width=125
    )

    assert len(wide_results) == 125

    for beam_result, exhaustive_result in zip(
            wide_results, exhaustive_results):
        assert abs(
            beam_result["score"]
            - exhaustive_result["score"]
        ) < 1e-9

    print("All real recommendation tests passed!")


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

    set_compatibility_mode("ml")

    reset_cache()

    try:

        print("\n---- Real Outfit Recommendation Demo ----")

        print(f"Wardrobe size: {len(wardrobe)}")

        test_real_recommendations(wardrobe)

        compare_real_searches(
            wardrobe,
            beam_width=10,
            top_k=3
        )

    finally:

        set_compatibility_mode("mock")


if __name__ == "__main__":
    main()