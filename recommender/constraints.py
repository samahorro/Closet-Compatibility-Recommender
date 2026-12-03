
from wardrobe import group_by_category, display_outfit, expand_outfit, wardrobe


# ---- Hard Constraints -----
# 1 top, 1 bottom, 1 pair of shoes
# no duplicate clothing items
# All selected items must be available in the user's wardrobe

# ----- Soft Constraints ----
# Higher predicted clothing compatibility
# matching a user's preferred style
# complementary colors
# preferred clothing items
# greater outfit diversity


REQUIRED_CATEGORIES = ("top", "bottom", "shoes")

def count_categories(outfit):

    category_counts = {}

    for item in outfit:

        category = item["category"]

        if category not in category_counts:
            category_counts[category] = 0


        category_counts[category] += 1

    return category_counts


# ----- Valid partial outfits ----
def is_valid_partial_outfit(outfit):

    category_counts = count_categories(outfit)

    seen_items = set()

    for item in outfit:

        item_id = item["item_id"]

        if item_id in seen_items:
            return False

        seen_items.add(item_id)


    for category, count in category_counts.items():

        if category not in REQUIRED_CATEGORIES:
            return False

        if count > 1:
            return False

    return True


# ---- Valid Complete outfits -----
def is_complete_outfit(outfit):

    if not is_valid_partial_outfit(outfit):
        return False

    category_counts = count_categories(outfit)

    for category in REQUIRED_CATEGORIES:

        if category_counts.get(category, 0) != 1:
            return False


    return True

def get_next_category(outfit):

    if not is_valid_partial_outfit(outfit):
        raise ValueError("Invalid outfit")

    category_counts = count_categories(outfit)

    for category in REQUIRED_CATEGORIES:

        if category_counts.get(category, 0) == 0:
            return category

    return None


# ----- Testing ------

def main():
    from wardrobe import item1, item2, item3, item4, item5, item6

    # ---- Testing get_next_category -----
    assert get_next_category([]) == "top"

    assert get_next_category([item1]) == "bottom"

    assert get_next_category([item1, item3]) == "shoes"

    assert get_next_category([item1, item3, item5]) is None

    print("All next category tests passed!")


if __name__ == "__main__":
    main()