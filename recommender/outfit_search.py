from .wardrobe import (
    expand_outfit,
    group_by_category
)

# recursive DFS requires we import more functions from other files
# wardrobe -> group_by_category
# constraints -> is_complete_outfit
# outfit_scoring -> calculate_outfit_score

from .constraints import (
    is_valid_partial_outfit,
    get_next_category,
    is_complete_outfit
)

from .outfit_scoring import calculate_outfit_score



# ---- Allowing the algorithm to choose valid outfits now ---
def expand_valid_outfits(current_outfit, grouped_wardrobe):

    if not is_valid_partial_outfit(current_outfit):
        return []


    next_category = get_next_category(current_outfit)

    if next_category is None:
        return []

    candidate_items = grouped_wardrobe.get(next_category, [])

    new_outfits = expand_outfit(current_outfit, candidate_items)

    valid_outfits = []

    for outfit in new_outfits:

        if is_valid_partial_outfit(outfit):
            valid_outfits.append(outfit)

    return valid_outfits


# ---- 6.4 Exhaustive Search ----- (12/2/26)
# ---- 10.4 Tracking Search Stats ----- (12/3/26)
# adding parameter stats and setting to None(default)
def exhaustive_search(wardrobe, stats=None):

    grouped_wardrobe = group_by_category(wardrobe)

    results = []

    # ---- 10.4 ----
    if stats is not None:

        stats.update({
            "generated_states": 1,
            "expanded_states": 0,
            "complete_evaluations": 0,
            "pruned_states": 0
        })


    def dfs(current_outfit):

        if is_complete_outfit(current_outfit):

            # 10.4
            if stats is not None:
                stats["complete_evaluations"] += 1


            score = calculate_outfit_score(current_outfit)

            results.append({
                "outfit": current_outfit,
                "score": score
            })

            return

        # 10.4
        if stats is not None:
            stats["expanded_states"] += 1

        successors = expand_valid_outfits(
            current_outfit,
            grouped_wardrobe
        )

        # 10.4
        if stats is not None:

            stats["generated_states"] += len(successors)

        for outfit in successors:

            dfs(outfit)
    dfs([])

    results.sort(
        key=lambda result: result["score"],
        reverse=True
    )

    return results


# ----- 7.3 Beam Search (Beam width = 5) -----
# Can lower the width to take fewer outfit scores or higher to increase it
# ---- 10.4.2 Tracking stats now ---- (10/3/26)
def beam_search(wardrobe, beam_width = 5, stats=None):

    if type(beam_width) is not int or beam_width < 1:
        raise ValueError("Beam width must be a positive integer")

    grouped_wardrobe = group_by_category(wardrobe)

    beam = [
        {
            "outfit": [],
            "score": 0.0
        }

    ]

    # 10.4.2
    if stats is not None:
        stats.update({
            "generated_states": 1,
            "expanded_states": 0,
            "complete_evaluations": 0,
            "pruned_states": 0
        })

    while beam:

        if all(
            is_complete_outfit(state["outfit"])
            for state in beam
        ):
            return beam

        candidates = []

        for state in beam:

            # 10.4.2
            if stats is not None:
                stats["expanded_states"] += 1


            current_outfit = state["outfit"]

            successors = expand_valid_outfits(current_outfit, grouped_wardrobe)

            # 10.4.2
            if stats is not None:
                stats["generated_states"] += len(successors)

            for outfit in successors:

                score = calculate_outfit_score(outfit)

                # 10.4.2
                if stats is not None:
                    if is_complete_outfit(outfit):
                        stats["complete_evaluations"] += 1

                candidates.append({
                    "outfit": outfit,
                    "score": score
                })

        candidates.sort(
            key=lambda result: result["score"],
            reverse=True
        )

        # 10.4.2
        if stats is not None:

            stats["pruned_states"] += max(0, len(candidates) - beam_width)

        beam = candidates[:beam_width]

    return []


# ----- 8.3 Top-K Outfit Recommendations -----

def recommend_outfits(wardrobe, top_k=3, beam_width=10, method="beam"):

    if not isinstance(top_k, int) or top_k < 1:
        raise ValueError("Top-k must a positive integer")

    if method == "exhaustive":
        results = exhaustive_search(wardrobe)

    elif method == "beam":
        if not isinstance(beam_width, int) or beam_width < 1:
            raise ValueError("Beam width must be a positive integer")

        effective_width = max(beam_width, top_k)
        results = beam_search(wardrobe, beam_width=effective_width)

    else:
        raise ValueError("Search method must be 'beam' or 'exhaustive'")

    return results[:top_k]


# ---- Testing constrained Expansion ---- (Passed)
def test_constrained_expansion():

    from wardrobe import (
    wardrobe,
    item1,
    item2,
    item3,
    item5,
    group_by_category
    )


    grouped = group_by_category(wardrobe)

    # Test 1: empty outfit
    assert len(expand_valid_outfits([], grouped)) == 2

    # Test 2: outfit containing a top
    assert len(expand_valid_outfits([item1], grouped)) == 2

    # Test 3: Outfit containing a top and bottom
    assert len(expand_valid_outfits([item1, item3], grouped)) == 2

    # Test 4: Complete outfit
    assert expand_valid_outfits([item1, item3, item5], grouped) == []

    # Test 5: Invalid outfit
    assert expand_valid_outfits([item1, item2], grouped) == []

    # Test 6: Empty wardrobe
    assert expand_valid_outfits([], {}) == []

    # Test 7: Missing required category
    assert expand_valid_outfits([item1], {"top": [item1, item2]}) == []

    # Test 8: Verify the selected category
    successors = expand_valid_outfits([item1], grouped)

    for outfit in successors:
        assert outfit[-1]["category"] == "bottom"
        assert is_valid_partial_outfit(outfit)


    print("All constrained expansion tests passed!")


# ---- Test: Exhaustive Search -----
def test_exhaustive_search():
    from wardrobe import (
        wardrobe,
        item1,
        item3,
        item5
    )

    results = exhaustive_search(wardrobe)

    # Test 1: Correct number of outfits
    assert len(results) == 8

    # Test 2: Every outfit is complete and valid
    for result in results:
        assert is_complete_outfit(result["outfit"])

    # Test 3: Correct highest score
    assert abs(results[0]["score"] - 0.90) < 1e-9

    # Test 4: Correct best outfit
    best_ids = {
        item["item_id"]
        for item in results[0]["outfit"]
    }

    assert best_ids == {"T2", "B2", "S2"}

    # Test 5: Results sorted in descending order
    for i in range(len(results) - 1):
        assert results[i]["score"] >= results[i + 1]["score"]

    # Test 6: No duplicate outfits
    unique_outfits = set()

    for result in results:
        outfit_ids = tuple(sorted(
            item["item_id"]
            for item in result["outfit"]
        ))

        unique_outfits.add(outfit_ids)

    assert len(unique_outfits) == len(results)

    # Test 7: Empty wardrobe
    assert exhaustive_search([]) == []

    # Test 8: Missing required category
    assert exhaustive_search([item1, item3]) == []

    # Test 9: Only one possible outfit
    single_result = exhaustive_search(
        [item1, item3, item5]
    )

    assert len(single_result) == 1

    assert abs(single_result[0]["score"] - 0.85) < 1e-9

    print("All exhaustive search tests passed!")

# ---- Test: Beam Search (Beam Width = 5) -----
def test_beam_search():
    from wardrobe import (
        wardrobe,
        item1,
        item3,
        item5
    )

    # Test 1: Beam width of 2
    results = beam_search(wardrobe, beam_width=2)

    assert len(results) == 2

    # Test 2: All returned outfits are complete
    for result in results:
        assert is_complete_outfit(result["outfit"])

    # Test 3: Correct highest score
    assert abs(results[0]["score"] - 0.90) < 1e-9

    # Test 4: Correct best outfit
    best_ids = {
        item["item_id"]
        for item in results[0]["outfit"]
    }

    assert best_ids == {"T2", "B2", "S2"}

    # Test 5: Results sorted correctly
    for i in range(len(results) - 1):
        assert results[i]["score"] >= results[i + 1]["score"]

    # Test 6: Beam width of 1
    narrow_results = beam_search(
        wardrobe,
        beam_width=1
    )

    assert len(narrow_results) == 1

    assert abs(narrow_results[0]["score"] - 0.85) < 1e-9

    # Test 7: Empty wardrobe
    assert beam_search([], beam_width=2) == []

    # Test 8: Missing required category
    assert beam_search(
        [item1, item3],
        beam_width=2
    ) == []

    # Test 9: Only one possible outfit
    single_result = beam_search(
        [item1, item3, item5],
        beam_width=2
    )

    assert len(single_result) == 1

    assert abs(single_result[0]["score"] - 0.85) < 1e-9

    # Test 10: Compare wide beam with exhaustive search
    exhaustive_results = exhaustive_search(wardrobe)

    wide_results = beam_search(
        wardrobe,
        beam_width=8
    )

    assert len(wide_results) == len(exhaustive_results)

    for beam_result, exhaustive_result in zip(
            wide_results,
            exhaustive_results
    ):
        assert abs(
            beam_result["score"] -
            exhaustive_result["score"]
        ) < 1e-9

    # Test 11: Invalid beam width
    try:
        beam_search(wardrobe, beam_width=0)

    except ValueError:
        pass

    else:
        raise AssertionError(
            "Expected ValueError for invalid beam width"
        )

    print("All beam search tests passed!")


# ----- Testing: Top-K Recommendations (8.5) -----
def test_recommend_outfits():
    from wardrobe import (
        wardrobe,
        item1,
        item3,
        item5
    )

    # Test 1: Default parameters
    results = recommend_outfits(wardrobe)

    assert len(results) == 3

    # Test 2: Request only one outfit
    results = recommend_outfits(
        wardrobe,
        top_k=1
    )

    assert len(results) == 1

    assert abs(results[0]["score"] - 0.90) < 1e-9

    # Test 3: Exhaustive search method
    results = recommend_outfits(
        wardrobe,
        top_k=3,
        method="exhaustive"
    )

    assert len(results) == 3

    # Test 4: Beam search method
    results = recommend_outfits(
        wardrobe,
        top_k=3,
        beam_width=5,
        method="beam"
    )

    assert len(results) == 3

    # Test 5: Top-K exceeds beam width
    results = recommend_outfits(
        wardrobe,
        top_k=5,
        beam_width=2
    )

    assert len(results) == 5

    # Test 6: More recommendations than possible
    results = recommend_outfits(
        wardrobe,
        top_k=20
    )

    assert len(results) == 8

    # Test 7: Every outfit is complete
    for result in results:
        assert is_complete_outfit(result["outfit"])

    # Test 8: Results are sorted
    for i in range(len(results) - 1):
        assert results[i]["score"] >= results[i + 1]["score"]

    # Test 9: Empty wardrobe
    assert recommend_outfits([]) == []

    # Test 10: Missing required category
    assert recommend_outfits(
        [item1, item3]
    ) == []

    # Test 11: Only one possible outfit
    results = recommend_outfits(
        [item1, item3, item5],
        top_k=5
    )

    assert len(results) == 1

    assert abs(results[0]["score"] - 0.85) < 1e-9

    # Test 12: Invalid Top-K
    try:

        recommend_outfits(wardrobe, top_k=0)

    except ValueError:

        pass

    else:

        raise AssertionError(
            "Expected ValueError for invalid Top-K"
        )

    # Test 13: Invalid search method
    try:

        recommend_outfits(
            wardrobe,
            method="invalid"
        )

    except ValueError:

        pass

    else:

        raise AssertionError(
            "Expected ValueError for invalid search method"
        )

    # Test 14: Invalid beam width
    try:

        recommend_outfits(
            wardrobe,
            beam_width=0
        )

    except ValueError:

        pass

    else:

        raise AssertionError(
            "Expected ValueError for invalid beam width"
        )

    print("All Top-K recommendation tests passed!")




def main():
    from wardrobe import wardrobe, display_outfit

    test_constrained_expansion()
    test_exhaustive_search()
    test_beam_search()
    test_recommend_outfits()

    top_k = 3
    beam_width = 5

    results = recommend_outfits(
        wardrobe,
        top_k=top_k,
        beam_width=beam_width,
        method="beam"
    )

    print("\n---- Top-K Outfit Recommendations ----")

    print(f"Requested recommendations: {top_k}")

    print(f"Beam width: {beam_width}")

    print(f"Recommendations found: {len(results)}")

    if not results:
        print("No valid outfits could be generated.")

        return

    for rank, result in enumerate(results, start=1):
        print(f"\n---- Outfit #{rank} ----")

        display_outfit(result["outfit"])

        print(
            f"Compatibility score: {result['score']:.4f}"
        )

if __name__ == "__main__":
    main()