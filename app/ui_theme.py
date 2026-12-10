"""Editorial layout and presentation for MAISON; no model/data logic."""
from pathlib import Path
import base64
from html import escape
import streamlit as st

IMAGE = Path(__file__).resolve().parent / "assets" / "maison_editorial.jpg"

CSS = r"""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Cormorant+Garamond:ital,wght@0,400;0,500;1,400;1,500&display=swap');
:root {--paper:#f8f8f7;--ink:#171819;--line:#d8d8d7;--muted:#717273;}
html,body,[data-testid="stApp"] {font-family:'DM Sans',Arial,sans-serif!important;color:var(--ink)!important}
[data-testid="stAppViewContainer"] {background:var(--paper)!important}
[data-testid="stHeader"] {background:transparent!important}
[data-testid="stSidebar"],[data-testid="stSidebarCollapsedControl"] {display:none!important}
[data-testid="stMainBlockContainer"] {max-width:1540px!important;padding:0 2.6rem 6rem!important}
[data-testid="stMainBlockContainer"] > div {gap:0!important}
h1,h2,h3 {color:var(--ink)!important}
h1,h2 {font-family:'Cormorant Garamond',Georgia,serif!important;font-weight:400!important;letter-spacing:-.045em!important}
h2 {font-size:clamp(2.5rem,4vw,4.5rem)!important;line-height:1.05!important}
h3 {font-size:1.35rem!important;font-weight:500!important;letter-spacing:-.025em!important}
p,span,label {font-family:'DM Sans',Arial,sans-serif}
.maison-navline {border-bottom:1px solid var(--line);margin-bottom:1.05rem}
.maison-logo {font-family:'Cormorant Garamond',Georgia,serif;font-size:2.1rem;letter-spacing:.37em;text-align:center;padding:.8rem 0 .15rem;color:#1b1b1b}
.maison-kicker {font-size:.66rem;letter-spacing:.22em;text-transform:uppercase;color:#797b7c}
.maison-running {border-top:1px solid var(--line);border-bottom:1px solid var(--line);padding:12px 0;margin:0 0 12px;font-size:.6rem;letter-spacing:.25em;text-align:center;color:#797979;text-transform:uppercase}
.maison-hero {display:grid;grid-template-columns:49% 51%;min-height:510px;border-bottom:1px solid var(--line);background:#f4f4f3;overflow:hidden}
.maison-hero-copy {padding:clamp(2.3rem,5vw,5.2rem);display:flex;flex-direction:column;justify-content:center}
.maison-hero h1 {font-family:'Cormorant Garamond',Georgia,serif!important;font-size:clamp(4.2rem,7.1vw,8rem)!important;line-height:.83!important;font-weight:400!important;color:#1b1b1b!important;margin:1.1rem 0 1.8rem!important;letter-spacing:-.065em!important}
.maison-hero h1 em {font-weight:400}
.maison-hero p {max-width:405px;font-size:.95rem;line-height:1.8;color:#66696a!important}
.maison-hero img {width:100%;height:100%;min-height:510px;object-fit:cover;object-position:center 32%;display:block}
.maison-hero-image {position:relative;background:#e9e7e3;overflow:hidden}
.maison-photo-stamp {position:absolute;bottom:24px;left:24px;background:rgba(248,248,247,.95);padding:13px 19px;letter-spacing:.18em;font-size:.66rem;text-transform:uppercase}
.maison-hero-number {border-top:1px solid #b7b7b5;margin-top:2rem;padding-top:.6rem;font-size:.64rem;letter-spacing:.22em}
.maison-section-head {border-bottom:1px solid var(--line);padding:24px 0 12px;display:flex;justify-content:space-between;gap:20px;align-items:end}
.maison-section-head h2 {font-size:clamp(2.8rem,5vw,5.2rem)!important;margin:0!important}
.maison-section-head p {font-size:.78rem;max-width:280px;line-height:1.7;color:var(--muted);margin:0}
.maison-feature {min-height:185px;padding:22px 17px 20px 4px;border-right:1px solid var(--line)}
.maison-feature .number {font-family:'Cormorant Garamond',Georgia,serif;font-size:4rem;color:#c5c6c7;line-height:.95}
.maison-feature h3 {font-family:'Cormorant Garamond',Georgia,serif!important;font-size:2rem!important;margin:.65rem 0 .3rem!important}
.maison-feature p {color:#747677;font-size:.8rem;line-height:1.8;max-width:320px}
.maison-eyebrow {font-size:.66rem;letter-spacing:.22em;text-transform:uppercase;color:#777b7d;margin-bottom:1rem}
.maison-studio-panel {background:#eeefed;border:1px solid #dedfdb;padding:27px;min-height:270px}
.maison-studio-panel h3 {font-family:'Cormorant Garamond',Georgia,serif!important;font-size:2.25rem!important;margin:0 0 .6rem!important}
.maison-studio-panel p {line-height:1.8;color:#6b6d6e;font-size:.86rem}
.maison-empty {min-height:140px;border:1px solid #d6d8d7;background:#f1f1f0;display:flex;align-items:center;justify-content:center;color:#747677;font-size:.85rem;text-align:center;padding:18px}
.maison-cardtitle {font-family:'Cormorant Garamond',Georgia,serif;font-size:1.75rem;line-height:1.1;margin:.3rem 0 0;color:#242526}
.maison-rule {border-bottom:1px solid var(--line);margin:1.5rem 0 1rem}
.maison-footer {border-top:1px solid #d4d4d3;margin-top:4rem;padding:2rem 0;color:#7a7b7b;font-size:.67rem;letter-spacing:.18em;text-transform:uppercase}
[data-testid="stImage"] img {border-radius:0!important}
[data-testid="stFileUploader"] {background:#fff;border:1px solid #dededc;padding:12px}
[data-testid="stFileUploaderDropzone"] {background:#f5f5f4!important;border:1px dashed #c2c3c2!important;border-radius:0!important}
[data-testid="stAlert"] {background:#eeeef0!important;border:1px solid #d9dbde!important;border-radius:0!important}
[data-testid="stAlert"] * {color:#35383b!important}
.stButton>button {background:#202122!important;color:#fff!important;border:1px solid #202122!important;border-radius:0!important;letter-spacing:.08em!important;font-size:.75rem!important;text-transform:uppercase!important;padding:.65rem 1.1rem!important;transition:background .2s ease!important}
.stButton>button:hover {background:#55595b!important;color:white!important;border-color:#55595b!important}
[data-baseweb="input"]>div,[data-baseweb="select"]>div {border-radius:0!important;background:#fff!important}
[data-testid="stMetric"] {background:#f1f1f0!important;padding:14px 18px;border:1px solid var(--line)}
div[data-testid="stSegmentedControl"] {justify-content:flex-end!important}
div[data-testid="stSegmentedControl"] button {border-radius:0!important;font-size:.76rem!important}
@media(max-width:900px){[data-testid="stMainBlockContainer"]{padding:0 1rem 3rem!important}.maison-hero{grid-template-columns:1fr}.maison-hero-copy{min-height:330px;padding:2rem}.maison-hero img{height:360px;min-height:360px}.maison-hero h1{font-size:4.4rem!important}.maison-section-head{display:block}}
@media(prefers-reduced-motion:reduce){*,*::before,*::after{scroll-behavior:auto!important;animation:none!important;transition:none!important}}

/* V3 layout refinement: grid discipline and consistent vertical rhythm */
[data-testid="stMainBlockContainer"] {
  max-width: 1440px !important;
  padding: 0 3.2rem 5rem !important;
  margin-inline: auto !important;
}
[data-testid="stMainBlockContainer"] > div {
  gap: 0.75rem !important;
}
[data-testid="stMainBlockContainer"] [data-testid="stHorizontalBlock"] {
  align-items: stretch !important;
  column-gap: clamp(1.25rem, 2.5vw, 2.8rem) !important;
}
[data-testid="stMainBlockContainer"] [data-testid="column"] {
  min-width: 0 !important;
}
.maison-logo {padding: 1.25rem 0 1rem; line-height:1; white-space:nowrap;}
.maison-navline {margin: 0 0 0.45rem;}
.maison-running {padding: 11px 12px; margin:0 0 1.25rem; line-height:1.45;}
.maison-hero {min-height: 480px; grid-template-columns: 52% 48%; margin-bottom: 1.9rem;}
.maison-hero-copy {padding: clamp(2.2rem, 4.2vw, 4.4rem);}
.maison-hero h1 {font-size: clamp(4rem, 6.5vw, 7.6rem) !important; line-height:.91!important; overflow-wrap:normal;}
.maison-hero img {min-height:480px;max-height:600px;}
.maison-section-head {margin: 2.5rem 0 1.3rem; padding: 0 0 1rem; align-items:end;}
.maison-section-head h2 {font-size:clamp(2.7rem,4.1vw,4.3rem)!important;line-height:1.05!important;}
.maison-section-head p {font-size:.84rem; max-width:370px; text-align:right;}
.maison-feature {box-sizing:border-box;min-height:235px;padding:2rem 1.5rem 1.6rem 0;}
.maison-feature .number {font-size:4.1rem;}
.maison-feature h3 {margin:.8rem 0 .4rem!important;}
.maison-feature p {max-width:350px;}
.maison-studio-panel {min-height:315px;box-sizing:border-box;padding:2.2rem;}
.maison-empty {min-height:175px; margin-top:.4rem;}
[data-testid="stFileUploader"] {padding:1rem;box-sizing:border-box;}
[data-testid="stFileUploaderDropzone"] {min-height:112px;display:flex;align-items:center;}
[data-testid="stMetric"] {margin-top:.7rem;}
[data-testid="stMainBlockContainer"] .stButton > button {min-height:42px;}
[data-testid="stImage"] {margin-bottom:.2rem;}
.maison-cardtitle {margin:.65rem 0 .1rem;}
.maison-footer {margin-top: 4.5rem;}
@media(max-width:1000px){
  [data-testid="stMainBlockContainer"] {padding:0 1.5rem 3.5rem!important}
  .maison-hero {min-height:430px;}
  .maison-hero img{min-height:430px}
  .maison-hero h1{font-size:clamp(3.5rem,6vw,5.3rem)!important}
}
@media(max-width:700px){
  [data-testid="stMainBlockContainer"]{padding:0 1rem 3rem!important}
  .maison-hero{grid-template-columns:1fr;min-height:auto}
  .maison-hero img{min-height:320px;height:320px}
  .maison-section-head{display:block;margin:2rem 0 1rem}
  .maison-section-head p{text-align:left;margin-top:.6rem}
  .maison-feature{min-height:auto;border-right:0;border-bottom:1px solid var(--line);padding:1.2rem 0}
  .maison-logo{letter-spacing:.18em;font-size:1.5rem}
  .maison-running{letter-spacing:.1em;font-size:.55rem}
}


/* V6: native two-way navigation in the former announcement strip. */
.st-key-maison-nav-region {
    border-top: 1px solid var(--line) !important;
    border-bottom: 1px solid var(--line) !important;
    margin: 0 0 1.15rem !important;
    padding: .32rem 0 !important;
}
.st-key-maison-nav-region [data-testid="stHorizontalBlock"] {
    align-items: center !important;
    column-gap: .65rem !important;
}
.st-key-maison-nav-region .stButton > button {
    background: transparent !important;
    border: 0 !important;
    border-bottom: 1px solid transparent !important;
    box-shadow: none !important;
    border-radius: 0 !important;
    color: #777 !important;
    font: 600 .7rem 'DM Sans', Arial, sans-serif !important;
    letter-spacing: .14em !important;
    padding: .45rem .1rem !important;
    min-height: 34px !important;
    width: 100% !important;
    transition: color .15s ease, border-color .15s ease !important;
    cursor: pointer !important;
}
.st-key-maison-nav-region .stButton > button[kind="primary"] {
    color: #1a1a1a !important;
    border-bottom-color: #1a1a1a !important;
}
.st-key-maison-nav-region .stButton > button:hover {
    background: transparent !important;
    color: #1a1a1a !important;
    border-bottom-color: #808080 !important;
}
.st-key-maison-nav-region .stButton > button:focus-visible {
    outline: 2px solid #1a1a1a !important;
    outline-offset: 2px !important;
}
@media (max-width: 720px) {
    .st-key-maison-nav-region [data-testid="stHorizontalBlock"] {column-gap: .25rem !important;}
    .st-key-maison-nav-region .stButton > button {font-size: .59rem !important;letter-spacing: .035em !important;}
}


/* Soft editorial motion for the fashion portrait. */
.maison-hero-image {
    isolation: isolate;
    animation: maison-photo-reveal 1.35s cubic-bezier(.2,.7,.2,1) both;
}
.maison-hero-image > img {
    transform-origin: 50% 40%;
    animation: maison-photo-drift 18s ease-in-out 1.35s infinite alternate;
    will-change: transform;
}
.maison-hero-image .maison-photo-stamp {
    animation: maison-caption-reveal .85s ease-out .75s both;
}
@keyframes maison-photo-reveal {
    from { opacity: 0; filter: brightness(1.08); }
    to { opacity: 1; filter: brightness(1); }
}
@keyframes maison-photo-drift {
    from { transform: scale(1); }
    to { transform: scale(1.065); }
}
@keyframes maison-caption-reveal {
    from { opacity: 0; transform: translateY(8px); }
    to { opacity: 1; transform: translateY(0); }
}
@media (prefers-reduced-motion: reduce) {
    .maison-hero-image,
    .maison-hero-image > img,
    .maison-hero-image .maison-photo-stamp {
        animation: none !important;
        filter: none !important;
        transform: none !important;
        will-change: auto !important;
    }
}


/* DESIGN 1: original MAISON header, distinct product-led shopping layout. */
.maison-shopping-intro {border-top:1px solid var(--line);padding:1.05rem 0 1.4rem;
  margin-top:1.5rem;font-size:.68rem;letter-spacing:.24em;color:#222;}
.maison-shopping-intro span {color:#999;letter-spacing:.15em}
.maison-shopping-frame-label {display:flex;justify-content:space-between;gap:1rem;
  font-size:.67rem;letter-spacing:.18em;padding:.8rem 0;color:#444;}
.maison-shopping-frame-label span {color:#939393}
.maison-shopping-placeholder {height:570px;max-height:65vw;min-height:400px;background:#eeece8;
  border:1px solid #e2dfdb;display:flex;flex-direction:column;align-items:center;
  justify-content:center;text-align:center;padding:2rem;position:relative;}
.maison-shopping-placeholder-id {position:absolute;top:2rem;left:2rem;font-size:.6rem;
  letter-spacing:.22em;color:#8b8884}
.maison-shopping-placeholder-title {font-family:'Cormorant Garamond',Georgia,serif;
  font-size:clamp(2.6rem,4.1vw,4.8rem);line-height:1.07;letter-spacing:-.03em;color:#333;}
.maison-shopping-placeholder-title em {font-weight:400;}
.maison-shopping-placeholder p {max-width:270px;color:#777;font-size:.85rem;line-height:1.65;margin-top:1.5rem;}
.maison-shopping-placeholder-no {position:absolute;bottom:2rem;right:2rem;color:#aaa;
  font-family:'Cormorant Garamond',Georgia,serif;font-size:1.5rem}
.maison-shopping-photo-note {font-size:.62rem;letter-spacing:.17em;text-transform:uppercase;
  padding:1rem;text-align:center;background:#eeece8;color:#67635f}
.maison-shopping-copy {padding:.8rem 0 1rem;}
.maison-shopping-copy h1 {font-family:'Cormorant Garamond',Georgia,serif!important;
  font-size:clamp(3.8rem,6.5vw,7.1rem)!important;font-weight:400!important;
  line-height:.9!important;letter-spacing:-.065em!important;margin:1.25rem 0!important;}
.maison-shopping-copy h1 em {font-weight:400;}
.maison-shopping-copy p {font-size:.94rem;line-height:1.85;color:#656565;max-width:460px;}
.maison-shopping-hairline {border-top:1px solid #bdbab6;margin:1.6rem 0;}
.maison-shopping-summary {display:grid;grid-template-columns:1.6fr .9fr 1.1fr 1.1fr;
  border-top:1px solid #bcbab8;border-bottom:1px solid #bcbab8;
  margin:2.8rem 0 0;padding:1.5rem 0;}
.maison-shopping-summary>div {display:flex;flex-direction:column;gap:.65rem;padding:0 1rem;
  border-right:1px solid #c9c8c6;min-width:0;}
.maison-shopping-summary>div:first-child {padding-left:0;}
.maison-shopping-summary>div:last-child {border-right:0;}
.maison-shopping-summary span {font-size:.63rem;letter-spacing:.19em;color:#6e6e6d;}
.maison-shopping-summary strong {font-family:'Cormorant Garamond',Georgia,serif;
  font-weight:500;font-size:clamp(1.25rem,2vw,2rem);overflow-wrap:anywhere;line-height:1.2;}
@media(max-width:800px){
  .maison-shopping-summary {grid-template-columns:1fr 1fr;row-gap:1.5rem;}
  .maison-shopping-summary>div:nth-child(2){border-right:0;}
  .maison-shopping-placeholder{min-height:350px;height:400px;max-height:none;}
  .maison-shopping-copy h1 {font-size:4.5rem!important;}
}


/* Keep the original photo stamp centered beneath the portrait. */
.maison-hero-image .maison-photo-stamp {
    left: 50%;
    transform: translateX(-50%);
    white-space: nowrap;
}
@keyframes maison-caption-reveal {
    from { opacity: 0; transform: translate(-50%, 8px); }
    to { opacity: 1; transform: translate(-50%, 0); }
}
@media (prefers-reduced-motion: reduce) {
    .maison-hero-image .maison-photo-stamp { transform: translateX(-50%) !important; }
}


/* Shopping edit: soft fade-in, with a gentle stagger between columns. */
@keyframes maison-shopping-enter {
    from { opacity: 0; transform: translateY(18px); }
    to   { opacity: 1; transform: translateY(0); }
}
.maison-shopping-intro {
    animation: maison-shopping-enter 750ms ease-out both;
}
/* Target only the two shopping-page columns; leave My Closet alone. */
div[data-testid="stColumn"]:has(.maison-shopping-copy) {
    animation: maison-shopping-enter 950ms cubic-bezier(.2,.7,.2,1) 120ms both;
}
div[data-testid="stColumn"]:has(.maison-shopping-frame-label) {
    animation: maison-shopping-enter 1100ms cubic-bezier(.2,.7,.2,1) 250ms both;
}
@media (prefers-reduced-motion: reduce) {
    .maison-shopping-intro,
    div[data-testid="stColumn"]:has(.maison-shopping-copy),
    div[data-testid="stColumn"]:has(.maison-shopping-frame-label) {
        animation: none !important;
        transform: none !important;
        opacity: 1 !important;
    }
}

</style>
"""


def apply_theme():
    st.markdown(CSS, unsafe_allow_html=True)


def hero(title: str, description: str, eyebrow: str = "THE INTELLIGENT WARDROBE"):
    photo = ""
    if IMAGE.exists():
        encoded = base64.b64encode(IMAGE.read_bytes()).decode("ascii")
        photo = f'<img src="data:image/jpeg;base64,{encoded}" alt="MAISON original editorial fashion portrait">'
    # Titles are authored by the app; escape them as well for safe HTML.
    parts = title.split(", ", 1)
    big_title = escape(parts[0]) + ("<br><em>" + escape(parts[1]) + "</em>" if len(parts)>1 else "")
    st.markdown(f'''<div class="maison-hero"><div class="maison-hero-copy">
      <span class="maison-eyebrow">{escape(eyebrow)}</span><h1>{big_title}</h1>
      <p>{escape(description)}</p><div class="maison-hero-number">MAISON / EDITION 001</div>
      </div><div class="maison-hero-image">{photo}<span class="maison-photo-stamp">The art of getting dressed</span></div></div>''',unsafe_allow_html=True)


def section(title, description=""):
    st.markdown(f'<div class="maison-section-head"><h2>{escape(title)}</h2><p>{escape(description)}</p></div>',unsafe_allow_html=True)


def feature(number,title,description):
    st.markdown(f'<div class="maison-feature"><div class="number">{escape(number)}</div><h3>{escape(title)}</h3><p>{escape(description)}</p></div>',unsafe_allow_html=True)
