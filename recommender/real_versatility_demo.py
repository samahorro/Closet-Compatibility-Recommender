from .dataset_loader import load_real_wardrobe
from .wardrobe_simulator import (
    create_simulated_wardrobe,
    select_candidate_items
)
from .wardrobe import display_outfit
from .constraints import is_complete_outfit
from .versatility import (
    calculate_versatility,
    compare_candidates,
    search_outfits_with_item
)
from .outfit_scoring import (
    set_compatibility_mode,
    reset_cache,
    get_cache_stats
)

# ---- Testing real versatility scoring -----


def test_real_versatility(wardrobe, candidates):
    reset_cache()

    candidate = candidates[0]

    results = search_outfits_with_item(
        wardrobe,
        candidate
    )

    # Test 1: Correct number of possible outfits
    assert len(results) == 25

    # Test 2: Every outfit satisfies constraints
    for result in results:
        assert is_complete_outfit(
            result["outfit"]
        )

    # Test 3: Every outfit contains the candidate
    for result in results:
        outfit_ids = {
            item["item_id"]
            for item in result["outfit"]
        }

        assert candidate["item_id"] in outfit_ids

    # Test 4: All compatibility scores are valid
    for result in results:
        assert 0.0 <= result["score"] <= 1.0

    # Test 5: Calculate real versatility
    result = calculate_versatility(
        wardrobe,
        candidate,
        threshold=0.50
    )

    assert result["total_outfits"] == 25

    assert 0.0 <= result["versatility_score"] <= 100.0

    # Test 6: Verify compatible outfit count
    expected_count = sum(
        outfit["score"] >= 0.50
        for outfit in results
    )

    assert result["compatible_count"] == expected_count

    # Test 7: Verify versatility formula
    expected_versatility = (
                                   expected_count / 25
                           ) * 100

    assert abs(
        result["versatility_score"]
        - expected_versatility
    ) < 1e-9

    # Test 8: Verify average compatibility
    expected_average = sum(
        outfit["score"]
        for outfit in results
    ) / len(results)

    assert abs(
        result["average_score"]
        - expected_average
    ) < 1e-9

    # Test 9: Verify best compatibility score
    assert abs(
        result["best_score"]
        - results[0]["score"]
    ) < 1e-9

    # Test 10: Threshold of zero
    zero_threshold = calculate_versatility(
        wardrobe,
        candidate,
        threshold=0.0
    )

    assert zero_threshold["versatility_score"] == 100.0

    # Test 11: Compare all candidates
    ranked_candidates = compare_candidates(
        wardrobe,
        candidates,
        threshold=0.50
    )

    assert len(ranked_candidates) == len(candidates)

    # Test 12: Candidates are correctly ranked
    for i in range(len(ranked_candidates) - 1):
        assert (
                ranked_candidates[i]["versatility_score"]
                >= ranked_candidates[i + 1]["versatility_score"]
        )

    print("All real versatility tests passed!")

def display_candidate_rankings(wardrobe, candidates, threshold=0.50):
    rankings = compare_candidates(
        wardrobe,
        candidates,
        threshold=threshold
    )

    print("\n---- Candidate Versatility Rankings ----")

    print(f"Compatibility threshold: {threshold:.2f}")

    for rank, result in enumerate(rankings, start=1):

        candidate = result["candidate_item"]

        print(f"\n---- Candidate #{rank} ----")

        print(f"Item: {candidate['title']}")

        print(f"Item ID: {candidate['item_id']}")

        print(
            f"Total possible outfits: "
            f"{result['total_outfits']}"
        )

        print(
            f"Compatible outfits: "
            f"{result['compatible_count']}"
        )

        print(
            f"Versatility score: "
            f"{result['versatility_score']:.2f}%"
        )

        print(
            f"Average compatibility: "
            f"{result['average_score']:.4f}"
        )

        print(
            f"Best outfit score: "
            f"{result['best_score']:.4f}"
        )

        if result["all_outfits"]:
            print("\nBest possible outfit:")

            display_outfit(
                result["all_outfits"][0]["outfit"]
            )

    return rankings

def evaluate_real_thresholds(wardrobe, candidates):
    thresholds = [
        0.40,
        0.45,
        0.50,
        0.55,
        0.60,
        0.65,
        0.70,
        0.80
    ]

    print("\n---- Real Threshold Evaluation ----")

    for threshold in thresholds:

        print(f"\nThreshold: {threshold:.2f}")

        rankings = compare_candidates(
            wardrobe,
            candidates,
            threshold=threshold
        )

        for result in rankings:
            candidate = result["candidate_item"]

            print(
                f"{candidate['title']}: "
                f"{result['versatility_score']:.2f}% "
                f"({result['compatible_count']}/"
                f"{result['total_outfits']} outfits)"
            )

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

    candidates = select_candidate_items(
        clothing_items,
        wardrobe,
        category="top",
        count=3,
        seed=42
    )

    set_compatibility_mode("ml")

    reset_cache()

    try:

        print("\n---- Real Versatility Demo ----")

        print(f"Wardrobe size: {len(wardrobe)}")

        print(f"Potential purchases: {len(candidates)}")

        test_real_versatility(
            wardrobe,
            candidates
        )

        reset_cache()

        display_candidate_rankings(
            wardrobe,
            candidates,
            threshold=0.50
        )

        evaluate_real_thresholds(
            wardrobe,
            candidates
        )

        print("\n---- Cache Statistics ----")

        print(get_cache_stats())

    finally:

        set_compatibility_mode("mock")


if __name__ == "__main__":
    main()