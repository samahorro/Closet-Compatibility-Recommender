import random
from .wardrobe import group_by_category
from .constraints import REQUIRED_CATEGORIES
from .dataset_loader import load_real_wardrobe

# ---- Simulated Wardrobe ---- 12/6/26
def create_simulated_wardrobe(
    clothing_items,
    tops=5,
    bottoms=5,
    shoes=5,
    seed=42):

    grouped_wardrobe = group_by_category(clothing_items)

    requested_counts = {
        "top": tops,
        "bottom": bottoms,
        "shoes": shoes
    }

    rng = random.Random(seed)


    simulated_wardrobe = []

    for category in REQUIRED_CATEGORIES:

        requested_count = requested_counts[category]

        if type(requested_count) is not int or requested_count < 0:
            raise ValueError(
                "Clothing counts must be non-negative integers"
            )

        available_items = grouped_wardrobe.get(
            category, []
        )

        if requested_count > len(available_items):
            raise ValueError(
                f"Not enough items in category: {category}"
            )

        selected_items = rng.sample(
            available_items,
            requested_count
        )

        simulated_wardrobe.extend(selected_items)

    return simulated_wardrobe

def select_candidate_items(
        clothing_items,
        wardrobe,
        category,
        count=3,
        seed=42):

    if category not in REQUIRED_CATEGORIES:
        raise ValueError("Invalid clothing category")

    if type(count) is not int or count < 0:
        raise ValueError(
            "Count must be a non-negative integer"
        )

    owned_item_id = {
        item["item_id"]
        for item in wardrobe
    }

    available_candidates = []

    for item in clothing_items:

        if (
            item["category"] == category
            and item["item_id"] not in owned_item_id
        ):

            available_candidates.append(item)

    if count > len(available_candidates):
        raise ValueError(
            "Not enouugh available candidate items"
        )

    rng = random.Random(seed)

    return rng.sample(
        available_candidates,
        count
    )

def test_wardrobe_simulator(clothing_items):
    wardrobe = create_simulated_wardrobe(
        clothing_items,
        tops=5,
        bottoms=5,
        shoes=5,
        seed=42
    )

    # Test 1: Correct wardrobe size
    assert len(wardrobe) == 15

    # Test 2: Correct category counts
    grouped = group_by_category(wardrobe)

    assert len(grouped["top"]) == 5
    assert len(grouped["bottom"]) == 5
    assert len(grouped["shoes"]) == 5

    # Test 3: No duplicate items
    item_ids = {
        item["item_id"]
        for item in wardrobe
    }

    assert len(item_ids) == len(wardrobe)

    # Test 4: Reproducibility
    second_wardrobe = create_simulated_wardrobe(
        clothing_items,
        seed=42
    )

    first_ids = [
        item["item_id"]
        for item in wardrobe
    ]

    second_ids = [
        item["item_id"]
        for item in second_wardrobe
    ]

    assert first_ids == second_ids

    # Test 5: Correct candidate count
    candidates = select_candidate_items(
        clothing_items,
        wardrobe,
        category="top",
        count=3
    )

    assert len(candidates) == 3

    # Test 6: Candidates are not already owned
    for candidate in candidates:
        assert candidate["item_id"] not in item_ids

    # Test 7: Correct candidate category
    for candidate in candidates:
        assert candidate["category"] == "top"

    # Test 8: Feature vectors remain intact
    for item in wardrobe + candidates:
        assert item["image"].shape == (2048,)
        assert item["text"].shape == (256,)

    # Test 9: Empty simulated wardrobe
    assert create_simulated_wardrobe(
        clothing_items,
        tops=0,
        bottoms=0,
        shoes=0
    ) == []

    # Test 10: Invalid requested quantity
    try:

        create_simulated_wardrobe(
            clothing_items,
            tops=-1
        )

    except ValueError:
        pass

    else:
        raise AssertionError(
            "Negative clothing count was accepted"
        )

    # Test 11: Invalid candidate category
    try:

        select_candidate_items(
            clothing_items,
            wardrobe,
            category="invalid"
        )

    except ValueError:
        pass

    else:
        raise AssertionError(
            "Invalid candidate category was accepted"
        )

    print("All wardrobe simulator tests passed!")

def main():
    clothing_items = load_real_wardrobe(
        verbose=False
    )

    test_wardrobe_simulator(clothing_items)

    wardrobe = create_simulated_wardrobe(
        clothing_items,
        tops=5,
        bottoms=5,
        shoes=5,
        seed=42
    )

    grouped = group_by_category(wardrobe)

    print("\n---- Simulated User Wardrobe ----")

    print(f"Total items: {len(wardrobe)}")

    for category in REQUIRED_CATEGORIES:

        items = grouped.get(category, [])

        print(f"\n{category.upper()} ({len(items)})")

        for item in items:
            print(
                f"{item['item_id']} - {item['title']}"
            )

    total_outfits = (
            len(grouped.get("top", []))
            * len(grouped.get("bottom", []))
            * len(grouped.get("shoes", []))
    )

    print(f"\nPossible outfits: {total_outfits}")

    candidates = select_candidate_items(
        clothing_items,
        wardrobe,
        category="top",
        count=3,
        seed=42
    )

    print("\n---- Potential Purchases ----")

    for candidate in candidates:
        print(
            f"{candidate['item_id']} - "
            f"{candidate['title']}"
        )


if __name__ == "__main__":
    main()