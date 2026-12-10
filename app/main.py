"""MAISON editorial Streamlit frontend. Model calls and session item schema retained."""
from io import BytesIO
import numpy as np
from PIL import Image
import streamlit as st
from app.ui_theme import apply_theme, hero, section, feature
from app.photo_features import featurize_photo
from ml.compatibility import predict_compatibility
from recommender.recommendation_service import (
    generate_recommendations, evaluate_potential_purchases
)

st.set_page_config(page_title="MAISON | Your intelligent wardrobe", page_icon="✦", layout="wide", initial_sidebar_state="collapsed")
apply_theme()
if "closet" not in st.session_state:
    st.session_state.closet = []

# Two-way navigation, placed in the editorial announcement strip.
# Native Streamlit button callbacks execute before each rerun, so the chosen
# page is available when the rest of the script renders.
if "maison_page" not in st.session_state:
    st.session_state.maison_page = "My Closet"


def switch_maison_page(page: str):
    st.session_state.maison_page = page


def clear_shopping_results():
    """Prevent old results being shown after the candidate or its details change."""
    for key in (
        "shopping_results", "shopping_similar", "shopping_versatility",
        "shopping_price", "shopping_evaluated_description",
    ):
        st.session_state.pop(key, None)


header_left, header_brand, header_right = st.columns(
    [1, 1.25, 1], gap="large", vertical_alignment="center"
)
with header_left:
    st.markdown('<span class="maison-kicker">Edition 001 / AI styling</span>', unsafe_allow_html=True)
with header_brand:
    st.markdown('<div class="maison-logo">MAISON</div>', unsafe_allow_html=True)

# Replaces the former "Curated by you ..." strip with clickable navigation.
with st.container(key="maison-nav-region"):
    nav_spacer_left, nav_closet, nav_buy, nav_spacer_right = st.columns(
        [2.1, 1, 1.4, 2.1], gap="small", vertical_alignment="center"
    )
    with nav_closet:
        st.button(
            "MY CLOSET",
            key="maison_nav_closet_v6",
            type="primary" if st.session_state.maison_page == "My Closet" else "secondary",
            on_click=switch_maison_page,
            args=("My Closet",),
            use_container_width=True,
        )
    with nav_buy:
        st.button(
            "SHOULD I BUY THIS?",
            key="maison_nav_buy_v6",
            type="primary" if st.session_state.maison_page == "Should I Buy This?" else "secondary",
            on_click=switch_maison_page,
            args=("Should I Buy This?",),
            use_container_width=True,
        )

mode = st.session_state.maison_page

if mode == "My Closet":
    hero("Wear what you own, beautifully.", "An intelligent approach to personal style. Build your collection, discover your favorite pairings, and make every piece count.")

    # The familiar MAISON introduction remains exclusive to My Closet.
    steps = st.columns(3, gap="large", vertical_alignment="top")
    with steps[0]:
        feature("01", "Collect", "Upload the pieces you already own, give each a category and a short description.")
    with steps[1]:
        feature("02", "Compare", "Use your trained compatibility model to find which pieces work together.")
    with steps[2]:
        feature("03", "Curate", "Explore your wardrobe or evaluate a potential purchase with more intention.")

@st.cache_resource
def load_bg_remover():
    from rembg import new_session
    return new_session("u2net")


def remove_bg(image_bytes):
    # Background removal is optional; import rembg only if the user clicks it.
    from rembg import remove
    session = load_bg_remover()
    processed_bytes = remove(image_bytes, session=session)
    return Image.open(BytesIO(processed_bytes)).convert("RGBA")


def prepare_recommender_wardrobe(closet):
    """Match the merged recommendation service's input item schema."""
    wardrobe = []
    for index, item in enumerate(closet):
        if item.get("category") not in {"Top", "Bottom", "Shoes"} or "features" not in item:
            continue
        wardrobe.append({
            "item_id": str(index),
            "title": item["description"],
            "category": item["category"].lower(),
            "image": item["features"]["image"],
            "text": item["features"]["text"],
        })
    return wardrobe


def calculate_image_similarity(features_a, features_b):
    a = np.asarray(features_a, dtype=np.float32)
    b = np.asarray(features_b, dtype=np.float32)
    denominator = np.linalg.norm(a) * np.linalg.norm(b)
    if denominator == 0:
        return 0.0
    return float(np.clip(np.dot(a, b) / denominator, -1.0, 1.0))


if mode == "My Closet":
    section("The wardrobe studio", "Add pieces to your collection. The items below are held in this browser session.")
    upload_col, guidance_col = st.columns([1.45, 1], gap="large", vertical_alignment="top")
    with upload_col:
        st.markdown('<div class="maison-eyebrow">01 / ADD A PIECE</div>', unsafe_allow_html=True)
        user_uploaded_file = st.file_uploader("Choose a clothing image", type=["jpg", "jpeg", "png"])
        if user_uploaded_file is not None:
            preview_col, fields_col = st.columns([0.85, 1.15], gap="medium")
            with preview_col:
                st.image(user_uploaded_file, caption="Your selected piece", width="stretch")
                if st.button("Remove Background"):
                    with st.spinner("Preparing your photo..."):
                        processed_image = remove_bg(user_uploaded_file.getvalue())
                        buffer = BytesIO()
                        processed_image.save(buffer, format="PNG")
                        st.session_state.processed_image = buffer.getvalue()
                        st.session_state.processed_file_id = user_uploaded_file.file_id
                if st.session_state.get("processed_file_id") == user_uploaded_file.file_id and "processed_image" in st.session_state:
                    st.image(st.session_state.processed_image, caption="Processed image", width="stretch")
            with fields_col:
                category = st.selectbox("Clothing category", ["Top", "Bottom", "Shoes", "Outerwear", "Accessory"])
                clothing_description = st.text_input("Clothing Description", placeholder="e.g. Ivory linen button-down")
                if st.button("Add to Closet", type="primary"):
                    if not clothing_description.strip():
                        st.warning("Please enter a clothing description.")
                    else:
                        saved_image = (st.session_state.processed_image
                                       if st.session_state.get("processed_file_id") == user_uploaded_file.file_id
                                       else user_uploaded_file.getvalue())
                        original_image = Image.open(BytesIO(user_uploaded_file.getvalue())).convert("RGB")
                        with st.spinner("Extracting image and text features..."):
                            ml_features = featurize_photo(original_image, clothing_description)
                        st.session_state.closet.append({
                            "name": user_uploaded_file.name,
                            "category": category,
                            "description": clothing_description,
                            "image": saved_image,
                            "features": ml_features,
                        })
                        st.success("Added to your wardrobe.")
                        st.rerun()
    with guidance_col:
        st.markdown('''<div class="maison-studio-panel"><div class="maison-eyebrow">THE CURATION NOTE</div>
        <h3>A closet worth rediscovering.</h3><p>Start with a favorite top, a pair of trousers, or shoes you wear on repeat.
        Clear photos and descriptive titles help your AI recognize each piece.</p></div>''', unsafe_allow_html=True)
        st.metric("Pieces in your closet", len(st.session_state.closet))

    section("Your collection", "The pieces you've uploaded, arranged as a personal fashion edit.")
    if not st.session_state.closet:
        st.markdown('<div class="maison-empty">YOUR COLLECTION IS WAITING — ADD YOUR FIRST PIECE ABOVE</div>', unsafe_allow_html=True)
    else:
        columns = st.columns(3, gap="medium")
        for index, item in enumerate(st.session_state.closet):
            with columns[index % 3]:
                st.image(item["image"], width="stretch")
                st.markdown(f'<div class="maison-cardtitle">Look {index + 1:02d}</div>', unsafe_allow_html=True)
                st.write(item.get("description", item["name"]))
                st.caption(item["category"])
                if st.button("Remove", key=f"remove_{index}"):
                    st.session_state.closet.pop(index)
                    st.rerun()

    section("In the fitting room", "Compare two pieces, or choose an anchor item for an outfit.")
    compare_col, outfit_col = st.columns(2, gap="large", vertical_alignment="top")
    with compare_col:
        st.markdown('<div class="maison-eyebrow">02 / COMPATIBILITY</div>', unsafe_allow_html=True)
        st.subheader("Pieces that belong together")
        ready_items = [(index, item) for index, item in enumerate(st.session_state.closet) if "features" in item]
        if len(ready_items) < 2:
            st.info("Add at least two described items to compare them.")
        else:
            item_options = {f"{index+1:02d} / {item['name']} ({item['category']})": index for index, item in ready_items}
            first_item = st.selectbox("First piece", list(item_options), key="compact_first")
            second_item = st.selectbox("Second piece", list(item_options), index=1, key="compact_second")
            if st.button("Check Compatibility!"):
                first_index = item_options[first_item]
                second_index = item_options[second_item]
                if first_index == second_index:
                    st.warning("Choose two different pieces.")
                else:
                    item_a = st.session_state.closet[first_index]
                    item_b = st.session_state.closet[second_index]
                    with st.spinner("Calculating compatibility..."):
                        score = predict_compatibility(item_a["features"], item_b["features"])
                    st.metric("Predicted Compatibility", f"{score * 100:.2f}%")
    with outfit_col:
        st.markdown('<div class="maison-eyebrow">03 / OUTFIT BUILDER</div>', unsafe_allow_html=True)
        st.subheader("Start with one piece")
        if not st.session_state.closet:
            st.info("Add clothing to your closet to begin building an outfit.")
        else:
            outfit_options = {f"{index+1:02d} / {item['name']} ({item['category']})": index for index, item in enumerate(st.session_state.closet)}
            selected_name = st.selectbox("Choose your anchor piece", list(outfit_options), key="outfit_selected")
            selected_index = outfit_options[selected_name]
            selected_item = st.session_state.closet[selected_index]
            st.image(selected_item["image"], width=180)
            if st.button("Generate Outfits"):
                recommender_wardrobe = prepare_recommender_wardrobe(st.session_state.closet)
                categories = {item["category"] for item in recommender_wardrobe}
                if not {"top", "bottom", "shoes"}.issubset(categories):
                    st.warning("Add at least one Top, Bottom, and Shoes item to generate outfits.")
                elif selected_item["category"].lower() not in {"top", "bottom", "shoes"}:
                    st.warning("Outfit generation currently supports Top, Bottom, and Shoes only.")
                else:
                    # Keep the chosen anchor in every recommended outfit.
                    anchor_category = selected_item["category"].lower()
                    anchor_id = str(selected_index)
                    filtered_wardrobe = [
                        item for item in recommender_wardrobe
                        if item["category"] != anchor_category or item["item_id"] == anchor_id
                    ]
                    with st.spinner("Curating outfits from your wardrobe..."):
                        results = generate_recommendations(
                            filtered_wardrobe, top_k=3, beam_width=50, method="beam"
                        )
                    st.caption(f"{results['recommendation_count']} curated outfit(s) found")
                    if not results["recommendations"]:
                        st.info("No complete outfit recommendations were found.")
                    for rank, rec in enumerate(results["recommendations"], start=1):
                        st.markdown(f'<div class="maison-eyebrow">LOOK {rank:02d} / RECOMMENDED OUTFIT</div>', unsafe_allow_html=True)
                        st.metric("Predicted Compatibility", f"{rec['score'] * 100:.2f}%")
                        look_cols = st.columns(3, gap="small")
                        for position, piece in enumerate(rec["outfit"]):
                            original_item = st.session_state.closet[int(piece["item_id"])]
                            with look_cols[position]:
                                st.image(original_item["image"], width="stretch")
                                st.write(original_item["description"])
                                st.caption(original_item["category"])
else:
    # DESIGN 1 — THE EDITORIAL SHOPPING EDIT
    # Unlike the closet hero, the shopper sees their prospective item as the
    # dominant image. All analysis below still comes from the merged services.
    st.markdown('<div class="maison-shopping-intro">THE SHOPPING EDIT <span> / PERSONAL STYLE, INTELLIGENT CHOICES</span></div>', unsafe_allow_html=True)
    details_col, image_col = st.columns([1, 1.25], gap="large", vertical_alignment="top")

    with image_col:
        st.markdown('<div class="maison-shopping-frame-label">THE CONSIDERED PIECE <span>001 / SHOPPING EDIT</span></div>', unsafe_allow_html=True)
        # Uploaded imagery is rendered with Streamlit, not embedded into raw HTML.
        if st.session_state.get("shopping_upload") is not None:
            st.image(st.session_state.shopping_upload, width="stretch")
            st.markdown('<div class="maison-shopping-photo-note">THE PIECE UNDER CONSIDERATION</div>', unsafe_allow_html=True)
        else:
            st.markdown('''<div class="maison-shopping-placeholder">
                <span class="maison-shopping-placeholder-id">MAISON / THE SHOPPING EDIT</span>
                <div class="maison-shopping-placeholder-title">A new piece.<br><em>A new possibility.</em></div>
                <p>Upload a photograph to see your potential purchase featured here.</p>
                <span class="maison-shopping-placeholder-no">01 — 03</span>
            </div>''', unsafe_allow_html=True)

    with details_col:
        st.markdown('''<div class="maison-shopping-copy">
            <div class="maison-eyebrow">AI-POWERED PURCHASE ANALYSIS</div>
            <h1>Should I<br>buy <em>this?</em></h1>
            <div class="maison-shopping-hairline"></div>
            <p>Make every new piece count. See how it pairs with the clothes
            you already own, and whether it adds something to your wardrobe.</p>
        </div>''', unsafe_allow_html=True)
        shopping_item = st.file_uploader(
            "UPLOAD THE PIECE YOU'RE CONSIDERING", type=["jpg", "jpeg", "png"],
            key="shopping_upload", on_change=clear_shopping_results,
        )
        shopping_description = ""
        clothing_price = None
        shopping_label = "Top"
        if shopping_item is not None:
            shopping_label = st.selectbox(
                "Category", ["Top", "Bottom", "Shoes", "Outerwear", "Accessory"],
                key="shopping_category", on_change=clear_shopping_results,
            )
            shopping_description = st.text_input(
                "Clothing Description", placeholder="e.g. Cream ribbed sweater",
                key="shopping_description", on_change=clear_shopping_results,
            )
            clothing_price = st.number_input(
                "Price of the item ($)", min_value=0.0, value=None,
                step=1.0, placeholder="Optional", key="clothing_price",
                on_change=clear_shopping_results,
            )
        if st.button("EVALUATE THIS PIECE", key="evaluate_shopping", use_container_width=True):
            if shopping_item is None:
                st.warning("Upload an image first.")
            elif not shopping_description.strip():
                st.warning("Enter a clothing description.")
            elif not st.session_state.closet:
                st.warning("Add clothing to your closet first!")
            else:
                shopping_image = Image.open(BytesIO(shopping_item.getvalue())).convert("RGB")
                with st.spinner("Analyzing the potential purchase..."):
                    shopping_features = featurize_photo(shopping_image, shopping_description)
                    matches = []
                    for item in st.session_state.closet:
                        if "features" not in item:
                            continue
                        score = predict_compatibility(shopping_features, item["features"])
                        matches.append({"item": item, "score": score})
                    matches.sort(key=lambda item: item["score"], reverse=True)

                    shopping_candidate = {
                        "item_id": "shopping_candidate",
                        "title": shopping_description,
                        "category": shopping_label.lower(),
                        "image": shopping_features["image"],
                        "text": shopping_features["text"],
                    }
                    similar = []
                    for item in st.session_state.closet:
                        if item["category"].lower() != shopping_candidate["category"] or "features" not in item:
                            continue
                        similarity = calculate_image_similarity(shopping_features["image"], item["features"]["image"])
                        similar.append({"item": item, "similarity": similarity})
                    similar.sort(key=lambda entry: entry["similarity"], reverse=True)

                    versatility = None
                    if shopping_candidate["category"] in {"top", "bottom", "shoes"}:
                        wardrobe = prepare_recommender_wardrobe(st.session_state.closet)
                        required = {"top", "bottom", "shoes"} - {shopping_candidate["category"]}
                        if required.issubset({item["category"] for item in wardrobe}):
                            evaluation = evaluate_potential_purchases(
                                wardrobe, [shopping_candidate], threshold=0.50, top_k=3
                            )
                            rankings = evaluation.get("rankings", [])
                            if rankings:
                                versatility = rankings[0]

                st.session_state.shopping_results = matches
                st.session_state.shopping_similar = similar
                st.session_state.shopping_versatility = versatility
                st.session_state.shopping_price = clothing_price
                st.session_state.shopping_evaluated_description = shopping_description
                st.success("Shopping item evaluated.")

    # A compact editorial summary is shown only AFTER the model has run.
    if "shopping_results" in st.session_state:
        matches = st.session_state.shopping_results
        versatility = st.session_state.get("shopping_versatility")
        price = st.session_state.get("shopping_price")
        strongest = max((float(row["score"]) for row in matches), default=None)
        description = st.session_state.get("shopping_evaluated_description", "Your prospective piece")
        from html import escape as escape_html
        price_text = f"${price:,.2f}" if price is not None else "Not entered"
        score_text = f"{strongest * 100:.1f}%" if strongest is not None else "Not available"
        versatility_text = (
            f"{versatility['versatility_score']:.1f}%"
            if versatility is not None else "Not available"
        )
        st.markdown(f'''<div class="maison-shopping-summary">
            <div><span>ITEM</span><strong>{escape_html(description)}</strong></div>
            <div><span>PRICE</span><strong>{escape_html(price_text)}</strong></div>
            <div><span>BEST PAIRWISE MATCH</span><strong>{escape_html(score_text)}</strong></div>
            <div><span>VERSATILITY SCORE</span><strong>{escape_html(versatility_text)}</strong></div>
        </div>''', unsafe_allow_html=True)
        st.caption("Scores are model estimates, not guarantees of personal taste or a purchase recommendation.")

    section("Your compatibility edit", "The best matching pieces are shown first.")
    if "shopping_results" not in st.session_state:
        st.markdown('<div class="maison-empty">UPLOAD AND EVALUATE A PIECE TO SEE MATCHES HERE</div>', unsafe_allow_html=True)
    else:
        results = st.session_state.shopping_results
        if not results:
            st.info("No items with features are available for comparison.")
        else:
            columns = st.columns(3, gap="medium")
            for index, result in enumerate(results):
                item = result["item"]
                with columns[index % 3]:
                    st.image(item["image"], width="stretch")
                    st.markdown(f'<div class="maison-cardtitle">Match {index+1:02d}</div>', unsafe_allow_html=True)
                    st.write(item["description"])
                    st.caption(item["category"])
                    st.metric("Predicted Compatibility", f'{result["score"]*100:.2f}%')
    if "shopping_results" in st.session_state:
        versatility = st.session_state.get("shopping_versatility")
        st.markdown('<div class="maison-rule"></div>', unsafe_allow_html=True)
        section("The versatility edit", "How many complete looks could this potential purchase unlock?")
        if versatility is None:
            st.info("For versatility, add pieces from the other required categories (Top, Bottom, Shoes).")
        else:
            score_col, compatible_col, total_col = st.columns(3)
            with score_col:
                st.metric("Versatility Score", f"{versatility['versatility_score']:.2f}%")
            with compatible_col:
                st.metric("Compatible outfits", versatility["compatible_count"])
            with total_col:
                st.metric("Possible outfits", versatility["total_outfits"])

        section("Pieces you already own", "Similar items in the same category, ranked by visual similarity.")
        similar = st.session_state.get("shopping_similar", [])
        if not similar:
            st.info("You don't currently own clothing in this category.")
        else:
            columns = st.columns(3, gap="medium")
            for index, result in enumerate(similar[:3]):
                with columns[index]:
                    st.image(result["item"]["image"], width="stretch")
                    st.write(result["item"]["description"])
                    st.metric("Visual Similarity", f"{result['similarity'] * 100:.2f}%")

        price = st.session_state.get("shopping_price")
        if price is not None:
            section("Cost per outfit", "An estimate based on compatible complete outfits.")
            if versatility is None:
                st.info("Add the other clothing categories to calculate cost per outfit.")
            elif versatility["compatible_count"] > 0:
                st.metric("Cost per Compatible Outfit", f"${price / versatility['compatible_count']:.2f}")
            else:
                st.info("No compatible outfits were found, so cost per outfit cannot be calculated.")

st.markdown('<div class="maison-footer">MAISON &nbsp; / &nbsp; INTELLIGENT STYLE, PERSONALLY CURATED &nbsp; / &nbsp; CPSC 481</div>', unsafe_allow_html=True)
