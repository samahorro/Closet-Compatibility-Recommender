import numpy as np
from numpy.matlib import empty

# --- Dictionary for items basic info ----

item1 = {
    "item_id": "T1",
    "title": "White cotton shirt",
    "category": "top",
    "image": np.zeros(2048, dtype=np.float32),
    "text": np.zeros(256, dtype=np.float32)
}

item2 = {
    "item_id": "T2",
    "title": "Black shirt",
    "category": "top",
    "image": np.zeros(2048, dtype=np.float32),
    "text": np.zeros(256, dtype=np.float32)
}

item3 = {
    "item_id": "B1",
    "title": "Blue jeans",
    "category": "bottom",
    "image": np.zeros(2048, dtype=np.float32),
    "text": np.zeros(256, dtype=np.float32)
}

item4 = {
    "item_id": "B2",
    "title": "Beige chinos",
    "category": "bottom",
    "image": np.zeros(2048, dtype=np.float32),
    "text": np.zeros(256, dtype=np.float32)
}

item5 = {
    "item_id": "S1",
    "title": "White sneakers",
    "category": "shoes",
    "image": np.zeros(2048, dtype=np.float32),
    "text": np.zeros(256, dtype=np.float32)
}

item6 = {
    "item_id": "S2",
    "title": "Black dress shoes",
    "category": "shoes",
    "image": np.zeros(2048, dtype=np.float32),
    "text": np.zeros(256, dtype=np.float32)
}


wardrobe = [item1, item2, item3, item4, item5, item6]

# # ---- Categorizing all the items of our wardrobe into a dictionary ----
# wardrobe_by_category = {}
#
# for item in wardrobe:
#   category = item["category"]
#
#   # If a category hasn't been keyed it is added
#   if category not in wardrobe_by_category:
#       wardrobe_by_category[category] = []
#
#   # If not it is appended to already existing category
#   wardrobe_by_category[category].append(item)
#
# # ---- Number of items in each category is tracked ----
# for category in wardrobe_by_category:
#     print(f"{category}: {len(wardrobe_by_category[category])} clothing items")



# ---- Function to group_by_category -----
def group_by_category(wardrobe):

    wardrobe_by_category = {}

    for item in wardrobe:
        category = item["category"]

        if category not in wardrobe_by_category:
            wardrobe_by_category[category] = []

        wardrobe_by_category[category].append(item)

    return wardrobe_by_category


# ---- Search Algorithm base -----
# using a list to test a complete outfit

outfit = [item1, item3, item5]


# ---- Display outfit function -----
def display_outfit(outfit):
    if len(outfit) == 0:
        print("Empty outfit")
        return

    for item in outfit:
        print(
            f"{item['item_id']} - "
            f"{item['title']} - "
            f"{item['category']}"
        )

# ---- Expanding outfits without violating constraint ----
def expand_outfit(current_outfit, candidate_items):
    new_outfits = []

    for item in candidate_items:
        new_outfit = current_outfit + [item]
        new_outfits.append(new_outfit)

    return new_outfits

# ---- Testing group_by_category -----
def test_group_by_category():

    grouped_wardrobe = group_by_category(wardrobe)

    assert len(grouped_wardrobe) == 3

    assert len(grouped_wardrobe["top"]) == 2
    assert len(grouped_wardrobe["bottom"]) == 2
    assert len(grouped_wardrobe["shoes"]) == 2

    assert len(wardrobe) == 6

    assert group_by_category([]) == {}

    print("group_by_category: All tests passed")

# ---- Testing expand_outfit() ---
def test_expand_outfit():

    grouped_wardrobe = group_by_category(wardrobe)

    current_outfit = [item1]

    possible_outfits = expand_outfit(current_outfit, grouped_wardrobe["bottom"])

    assert len(possible_outfits) == 2

    assert len(current_outfit) == 1

    for outfit in possible_outfits:
        assert len(outfit) == 2

    assert possible_outfits[0][1]["item_id"] == "B1"
    assert possible_outfits[1][1]["item_id"] == "B2"


    assert expand_outfit(current_outfit, []) == []

    print("expand_outfit: All tests passed")


# ---- Testing ----
# IN MAIN

# print("Item ID:", item1["item_id"])
# print("title:", item1["title"])
# print("Category:", item1["category"])
# print("Image shape:", item1["image"].shape)
# print("Text shape:", item1["text"].shape)


def main():

   grouped_wardrobe = group_by_category(wardrobe)

   print(" ----- Wardrobe Categories ------")

   for category, items in grouped_wardrobe.items():
       print(f"{category}: {len(items)} clothing items")

   print("\n ------ State expansion -----")

   current_outfit = [item1]

   possible_outfits = expand_outfit(current_outfit,
                                    grouped_wardrobe["bottom"])

   for outfit in possible_outfits:
       display_outfit(outfit)
       print()

   print("------ Testing ------ ")

   test_group_by_category()
   test_expand_outfit()

if __name__ == "__main__":
    main()