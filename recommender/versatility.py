from .wardrobe import group_by_category, display_outfit

from .constraints import (
    is_valid_partial_outfit,
    is_complete_outfit
)

from .outfit_search import expand_valid_outfits

from .outfit_scoring import calculate_outfit_score



# ----- 9.5 Fixed - item Exhaustive Search ----
def search_outfits_with_item(wardrobe, candidate_item):

    initial_outfit = [candidate_item]

    if not is_valid_partial_outfit(initial_outfit):
        raise ValueError("Invalid candidate clothing item")

    grouped_wardrobe = group_by_category(wardrobe)

    results = []

    def dfs(current_outfit):

        if is_complete_outfit(current_outfit):

            score = calculate_outfit_score(current_outfit)

            results.append({
                "outfit": current_outfit,
                "score": score
            })

            return

        successors = expand_valid_outfits(current_outfit, grouped_wardrobe)

        for outfit in successors:

            dfs(outfit)

    dfs(initial_outfit)


    results.sort(
        key=lambda result: result["score"],
        reverse=True
    )

    return results


# ----- 9.6 Versatility Scoring ----
def calculate_versatility(wardrobe, candidate_item, threshold=0.80):

    if not 0.0 <= threshold <= 1.0:
        raise ValueError("Threshold must be between 0.0 -> 1.0")

    results = search_outfits_with_item(wardrobe, candidate_item)

    total_outfits = len(results)

    compatible_outfits = []

    for result in results:

        if result["score"] >= threshold:
            compatible_outfits.append(result)

    compatible_count = len(compatible_outfits)

    if total_outfits == 0:

        versatility_score = 0.0
        average_score = 0.0
        best_score = 0.0

    else:

        versatility_score = (
            compatible_count / total_outfits
        ) * 100

        average_score = sum(
            result["score"]
            for result in results
        ) / total_outfits

        best_score = results[0]["score"]

    return {
        "candidate_item": candidate_item,
        "threshold": threshold,
        "total_outfits": total_outfits,
        "compatible_count": compatible_count,
        "versatility_score": versatility_score,
        "average_score": average_score,
        "best_score": best_score,
        "compatible_outfits": compatible_outfits,
        "all_outfits": results
    }

# ---- 9.8 Compare Candidate Items ----
def compare_candidates(wardrobe, candidate_items, threshold=0.80):

    results = []

    for candidate in candidate_items:

        result = calculate_versatility(
            wardrobe,
            candidate,
            threshold
        )

        results.append(result)

    results.sort(
        key=lambda result: (
            result["versatility_score"],
            result["average_score"],
            result["best_score"]
        ),
        reverse=True
    )

    return results

# Testing: fixed_item_search -----

def test_fixed_item_search():
    from wardrobe import (
        wardrobe,
        item1,
        item3,
        item5
    )

    # Test 1: Fixed top
    results = search_outfits_with_item(
        wardrobe,
        item1
    )

    assert len(results) == 4

    # Test 2: Every outfit contains the fixed item
    for result in results:
        item_ids = {
            item["item_id"]
            for item in result["outfit"]
        }

        assert item1["item_id"] in item_ids

        assert is_complete_outfit(result["outfit"])

    # Test 3: Correct highest score
    assert abs(results[0]["score"] - 0.85) < 1e-9

    # Test 4: Fixed bottom
    results = search_outfits_with_item(
        wardrobe,
        item3
    )

    assert len(results) == 4

    # Test 5: Fixed shoes
    results = search_outfits_with_item(
        wardrobe,
        item5
    )

    assert len(results) == 4

    # Test 6: Empty wardrobe
    assert search_outfits_with_item(
        [],
        item1
    ) == []

    # Test 7: Missing required category
    assert search_outfits_with_item(
        [item3],
        item1
    ) == []

    # Test 8: Candidate outside the wardrobe
    results = search_outfits_with_item(
        [item3, item5],
        item1
    )

    assert len(results) == 1

    assert abs(results[0]["score"] - 0.85) < 1e-9

    print("All fixed-item search tests passed!")

# Testing: Versatility calculation ----
def test_versatility():
    from wardrobe import (
        wardrobe,
        item1,
        item2
    )

    # Test 1: Default threshold
    result = calculate_versatility(
        wardrobe,
        item1
    )

    assert result["total_outfits"] == 4

    assert result["compatible_count"] == 1

    assert abs(
        result["versatility_score"] - 25.0
    ) < 1e-9

    # Test 2: Correct average score
    assert abs(
        result["average_score"] - (9.35 / 12)
    ) < 1e-9

    # Test 3: Correct best score
    assert abs(
        result["best_score"] - 0.85
    ) < 1e-9

    # Test 4: Evaluate second candidate
    result = calculate_versatility(
        wardrobe,
        item2
    )

    assert result["compatible_count"] == 1

    assert abs(
        result["versatility_score"] - 25.0
    ) < 1e-9

    # Test 5: Threshold of zero
    result = calculate_versatility(
        wardrobe,
        item1,
        threshold=0.0
    )

    assert result["versatility_score"] == 100.0

    # Test 6: Threshold of one
    result = calculate_versatility(
        wardrobe,
        item1,
        threshold=1.0
    )

    assert result["versatility_score"] == 0.0

    # Test 7: Empty wardrobe
    result = calculate_versatility(
        [],
        item1
    )

    assert result["total_outfits"] == 0

    assert result["versatility_score"] == 0.0

    # Test 8: Invalid threshold
    try:

        calculate_versatility(
            wardrobe,
            item1,
            threshold=1.5
        )

    except ValueError:

        pass

    else:

        raise AssertionError(
            "Expected ValueError for invalid threshold"
        )

    print("All versatility scoring tests passed!")

# Testing: Candidate comparison -----
def test_candidate_comparison():
    from wardrobe import (
        wardrobe,
        item1,
        item2
    )

    results = compare_candidates(
        wardrobe,
        [item1, item2]
    )

    # Test 1: Both candidates evaluated
    assert len(results) == 2

    # Test 2: Correct highest-ranked candidate
    assert (
            results[0]["candidate_item"]["item_id"]
            == "T2"
    )

    # Test 3: Correct versatility score
    assert abs(
        results[0]["versatility_score"] - 25.0
    ) < 1e-9

    # Test 4: Empty candidate list
    assert compare_candidates(
        wardrobe,
        []
    ) == []

    print("All candidate comparison tests passed!")


def main():
    from wardrobe import (
        wardrobe,
        item1,
        item2
    )

    test_fixed_item_search()
    test_versatility()
    test_candidate_comparison()

    threshold = 0.80

    results = compare_candidates(
        wardrobe,
        [item1, item2],
        threshold
    )

    print("\n---- Clothing Versatility Rankings ----")

    print(f"Compatibility threshold: {threshold:.2f}")

    for rank, result in enumerate(results, start=1):

        candidate = result["candidate_item"]

        print(f"\n---- Candidate #{rank} ----")

        print(f"Item: {candidate['title']}")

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
            f"Best compatibility: "
            f"{result['best_score']:.4f}"
        )

        print("\nCompatible outfit recommendations:")

        if not result["compatible_outfits"]:
            print("No outfits meet the threshold.")

        for outfit_result in result["compatible_outfits"]:
            display_outfit(outfit_result["outfit"])

            print(
                f"Compatibility score: "
                f"{outfit_result['score']:.4f}"
            )

            print()
if __name__ == "__main__":
    main()