from pathlib import Path
import json
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageOps

ROOT = Path(__file__).parent
MODEL_DIR = ROOT / 'models'
RESULT_DIR = ROOT / 'results'

st.set_page_config(
    page_title='Numera — Handwritten Math Symbol Recognition',
    page_icon='∑',
    layout='wide',
    initial_sidebar_state='expanded',
)

# Numera palette: taupe, warm cream, and pastel pink.
TAUPE = '#B49789'
CREAM = '#FFFDEB'
PINK = '#F8D9E8'
INK = '#302827'
MUTED = '#756B66'
ACCENT = '#C96F82'

st.markdown(f'''<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&family=DM+Mono:wght@400;500&display=swap');
:root{{--taupe:{TAUPE};--cream:{CREAM};--pink:{PINK};--ink:{INK};--muted:{MUTED};--accent:{ACCENT};}}
html,body,[class*="css"]{{font-family:'DM Sans',sans-serif;color:var(--ink);}}
.stApp{{background:var(--cream);}}
[data-testid="stHeader"]{{background:transparent;height:0;}}
[data-testid="stToolbar"]{{right:1rem;}}
[data-testid="stSidebar"]{{background:#F2E9E0;border-right:1px solid #D8C9BD;}}
[data-testid="stSidebar"] *{{color:var(--ink)!important;}}
[data-testid="stSidebar"] [data-testid="stRadio"]>div{{gap:7px;}}
[data-testid="stSidebar"] [data-testid="stRadio"] label{{padding:9px 12px;border-radius:11px;border:1px solid transparent;}}
[data-testid="stSidebar"] [data-testid="stRadio"] label:hover{{background:#E9DCD2;}}
[data-testid="stSidebar"] [data-testid="stRadio"] label:has(input:checked){{background:#fffefa;border:1px solid #DDCFC5;}}
.block-container{{max-width:1320px;padding-top:2.1rem;padding-bottom:3rem;}}
h1,h2,h3,h4,p,label,span,div{{color:inherit;}}
h1,h2,h3{{letter-spacing:-.035em;color:var(--ink)!important;}}
.page-kicker{{font-family:'DM Mono',monospace;font-size:12px;letter-spacing:.12em;font-weight:600;color:#B66E58;margin-bottom:14px;text-transform:uppercase;}}
.page-title{{font-size:clamp(2.1rem,3.2vw,2.8rem);font-weight:800;line-height:1.12;letter-spacing:-.045em;color:var(--ink);margin:0 0 14px;}}
.page-desc{{font-size:15px;line-height:1.7;color:var(--muted);margin-bottom:22px;}}
.section-rule{{height:1px;background:#DCCFC3;margin:20px 0 24px;}}
.panel{{background:#FFFEFA;border:1px solid #DCCFC3;border-radius:13px;padding:18px 18px 16px;}}
.panel-title{{font-size:17px;font-weight:700;margin-bottom:12px;color:var(--ink);}}
.metric-card{{background:#FFFEFA;border:1px solid #E0D5CB;border-top:2px solid var(--accent);border-radius:11px;padding:15px 17px;min-height:100px;}}
.metric-label{{font-size:10px;letter-spacing:.12em;font-weight:800;color:#81756F;text-transform:uppercase;}}
.metric-value{{font-family:'DM Mono',monospace;font-size:27px;font-weight:500;color:var(--ink);margin:5px 0 0;}}
.metric-note{{font-size:12px;color:var(--muted);margin-top:2px;}}
.question-card{{background:#FFFEFA;border:1px solid #DCCFC3;border-left:3px solid var(--accent);border-radius:12px;padding:20px 25px;margin:14px 0;}}
.question-kicker{{font-family:'DM Mono',monospace;font-size:11px;letter-spacing:.13em;color:#B66E58;font-weight:700;}}
.question-text{{font-family:Georgia,serif;font-size:35px;font-weight:700;color:var(--ink);margin-top:7px;}}
.symbol-tile{{background:#FFFEFA;border:1px solid #E0D5CB;border-radius:12px;padding:15px 8px;text-align:center;}}
.symbol{{font-size:30px;font-weight:700;color:var(--ink);}}
.small-muted{{font-size:12px;color:var(--muted);}}
div.stButton>button{{border-radius:10px;border:1px solid #D8C9BD;background:#FFFEFA;color:var(--ink);min-height:42px;font-weight:600;}}
div.stButton>button:hover{{border-color:var(--accent);color:#A85D70;background:#FFF9FC;}}
div.stButton>button[kind="primary"]{{background:var(--accent);border-color:var(--accent);color:white;}}
div.stButton>button[kind="primary"]:hover{{background:#B85F73;border-color:#B85F73;color:white;}}
.stProgress>div>div>div>div{{background:var(--accent);}}
.stTabs [data-baseweb="tab-list"]{{gap:8px;background:transparent;}}
.stTabs [data-baseweb="tab"]{{background:#FFFEFA;border:1px solid #E0D5CB;border-radius:9px 9px 0 0;}}
[data-testid="stFileUploader"]{{background:#FFFEFA;border:1px dashed #C9AFA2;border-radius:12px;padding:10px;}}
[data-testid="stSelectbox"]>div>div,[data-testid="stRadio"]{{color:var(--ink);}}
/* Keep widget labels readable on the cream background. */
.stApp [data-testid="stWidgetLabel"],.stApp [data-testid="stWidgetLabel"] p,.stApp [data-testid="stRadio"] label,.stApp [data-testid="stRadio"] label p,.stApp [data-testid="stCheckbox"] label,.stApp [data-testid="stCheckbox"] label p,.stApp [data-testid="stSelectbox"] label,.stApp [data-testid="stFileUploader"] label{{color:var(--ink)!important;opacity:1!important;}}
.stApp [data-testid="stMarkdownContainer"] p,.stApp [data-testid="stMarkdownContainer"] span{{color:var(--ink);}}
.stApp [data-baseweb="radio"] label,.stApp [data-baseweb="checkbox"] label{{color:var(--ink)!important;opacity:1!important;}}
[data-testid="stMetric"]{{background:#FFFEFA;border:1px solid #E0D5CB;border-radius:11px;padding:12px;}}
[data-testid="stDataFrame"]{{border:1px solid #E0D5CB;border-radius:10px;overflow:hidden;}}
footer{{visibility:hidden;}}

/* ===== Numera visual refresh: readable contrast + pastel color blocks ===== */
.stApp, [data-testid="stAppViewContainer"] {{ background: #FFFDEB !important; color: #302827 !important; }}
.block-container {{ padding-top: 2rem !important; }}
[data-testid="stSidebar"] {{ background: #EAD9CF !important; }}
[data-testid="stSidebar"] [data-testid="stRadio"] label {{ color: #302827 !important; }}
[data-testid="stSidebar"] [data-testid="stRadio"] label:has(input:checked) {{ background: #FFF8F2 !important; border-left: 4px solid #C96F82 !important; }}
.stApp [data-testid="stWidgetLabel"], .stApp [data-testid="stWidgetLabel"] *,
.stApp [data-testid="stMarkdownContainer"], .stApp [data-testid="stMarkdownContainer"] p,
.stApp [data-testid="stMarkdownContainer"] span, .stApp label, .stApp label p,
.stApp [data-baseweb="radio"] *, .stApp [data-baseweb="checkbox"] * {{
  color: #302827 !important; opacity: 1 !important;
}}
.page-kicker, .question-kicker {{ color: #B65F48 !important; }}
.page-desc, .subtle, .small-muted, .metric-note {{ color: #625752 !important; }}
.panel {{ background: #FFFEFA !important; border-color: #DCCFC3 !important; }}
.metric-card:nth-child(1) {{ background: #F8E4E8 !important; border-top-color: #C96F82 !important; }}
.metric-card:nth-child(2) {{ background: #F3E7D9 !important; border-top-color: #B49789 !important; }}
.metric-card:nth-child(3) {{ background: #EDE8D5 !important; border-top-color: #A99A70 !important; }}
.metric-card:nth-child(4) {{ background: #F7EFD0 !important; border-top-color: #C29B55 !important; }}
.metric-label {{ color: #665953 !important; }}
.metric-value {{ color: #302827 !important; }}
.question-card {{ background: #F8E4E8 !important; border-left-color: #C96F82 !important; }}
.symbol-tile {{ background: #FFFEFA !important; border-color: #DCCFC3 !important; }}
.symbol-tile:nth-child(3n+1) {{ background: #F8E4E8 !important; }}
.symbol-tile:nth-child(3n+2) {{ background: #F3E7D9 !important; }}
.symbol-tile:nth-child(3n) {{ background: #F7F0D8 !important; }}
.symbol {{ color: #302827 !important; }}
.panel b {{ color: #302827 !important; }}
[data-testid="stRadio"] label, [data-testid="stCheckbox"] label {{ color: #302827 !important; }}
[data-testid="stSelectbox"] [data-baseweb="select"] > div {{ background: #302827 !important; border-color: #302827 !important; }}
[data-testid="stSelectbox"] [data-baseweb="select"] *, [data-testid="stSelectbox"] svg {{ color: #FFFDF6 !important; fill: #FFFDF6 !important; }}
[data-testid="stProgress"] {{ margin: 4px 0 13px !important; }}
[data-testid="stProgress"] > div {{ background: #E8DCD2 !important; }}
[data-testid="stProgress"] > div > div {{ background: #C96F82 !important; }}
.stApp [data-testid="stMarkdownContainer"] b {{ color: #302827 !important; }}
[data-testid="stFileUploader"] {{ background: #F8E9ED !important; }}
[data-testid="stDataFrame"], [data-testid="stTable"] {{ background: #FFFEFA !important; }}
[data-testid="stMetric"] {{ background: #F8E4E8 !important; }}
div.stButton > button {{ color: #302827 !important; background: #FFFEFA !important; }}
div.stButton > button[kind="primary"] {{ color: #FFFFFF !important; background: #C96F82 !important; }}
div.stButton > button[kind="primary"]:hover {{ background: #B85F73 !important; }}
.stAlert, [data-testid="stAlert"] {{ color: #302827 !important; }}
.quiz-result {{ border-radius: 11px; padding: 15px 17px; margin: 10px 0 14px; font-size: 15px; line-height: 1.55; font-weight: 650; }}
.quiz-result * {{ opacity: 1 !important; }}
.quiz-result-success {{ background: #123D2D !important; border: 1px solid #0D3325 !important; color: #FFFFFF !important; }}
.quiz-result-success, .quiz-result-success p, .quiz-result-success span, .quiz-result-success strong {{ color: #FFFFFF !important; }}
.quiz-result-wrong {{ background: #F8E4E8 !important; border: 1px solid #D99AAA !important; color: #302827 !important; }}
.quiz-result-wrong, .quiz-result-wrong p, .quiz-result-wrong span, .quiz-result-wrong strong {{ color: #302827 !important; }}
</style>''', unsafe_allow_html=True)


@st.cache_data
def get_classes():
    p = MODEL_DIR / 'class_names.json'
    return json.loads(p.read_text(encoding='utf-8')) if p.exists() else [str(i) for i in range(19)]


@st.cache_resource(show_spinner='Memuat model...')
def load_model(model_name):
    import tensorflow as tf
    return tf.keras.models.load_model(MODEL_DIR / model_name, compile=False)


def _square_pad(image: Image.Image, pad_ratio: float = 0.22, min_pad: int = 10) -> Image.Image:
    rgb = image.convert('RGB')
    gray = ImageOps.grayscale(rgb)
    arr = np.asarray(gray)
    mask = arr < 245
    if not mask.any():
        return ImageOps.fit(rgb, (128, 128)).convert('RGB')
    ys, xs = np.where(mask)
    x0, y0, x1, y1 = int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1
    pad = max(min_pad, int(max(x1 - x0, y1 - y0) * pad_ratio))
    box = (max(0, x0 - pad), max(0, y0 - pad), min(rgb.width, x1 + pad), min(rgb.height, y1 + pad))
    crop = rgb.crop(box)
    side = max(crop.size)
    square = Image.new('RGB', (side, side), (255, 255, 255))
    square.paste(crop, ((side - crop.width) // 2, (side - crop.height) // 2))
    return square


def split_digits_image(image: Image.Image, min_area: int = 40, gap_threshold: int = 10):
    """Segmentasi komponen/digit secara horizontal agar angka multi-digit (mis. 13) bisa dibaca per digit."""
    rgb = image.convert('RGB')
    gray = ImageOps.grayscale(rgb)
    arr = np.asarray(gray)
    mask = arr < 240
    if not mask.any():
        return []

    try:
        from scipy.ndimage import label
        labeled, num_features = label(mask)
        boxes = []
        for comp_id in range(1, num_features + 1):
            ys, xs = np.where(labeled == comp_id)
            if len(xs) >= min_area:
                boxes.append((int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1))
    except ImportError:
        h, w = mask.shape
        visited = np.zeros_like(mask, dtype=bool)
        boxes = []
        for y in range(h):
            for x in range(w):
                if mask[y, x] and not visited[y, x]:
                    stack = [(y, x)]
                    visited[y, x] = True
                    ys, xs = [], []
                    while stack:
                        cy, cx = stack.pop()
                        ys.append(cy)
                        xs.append(cx)
                        for ny, nx in ((cy - 1, cx), (cy + 1, cx), (cy, cx - 1), (cy, cx + 1)):
                            if 0 <= ny < h and 0 <= nx < w and mask[ny, nx] and not visited[ny, nx]:
                                visited[ny, nx] = True
                                stack.append((ny, nx))
                    if len(xs) >= min_area:
                        boxes.append((min(xs), min(ys), max(xs) + 1, max(ys) + 1))

    if not boxes:
        return [rgb]

    boxes.sort(key=lambda b: b[0])
    merged = [list(boxes[0])]
    for x0, y0, x1, y1 in boxes[1:]:
        px0, py0, px1, py1 = merged[-1]
        # Gabungkan noise/titik kecil yang terlalu dekat dengan kotak sebelumnya.
        area_curr = (x1 - x0) * (y1 - y0)
        if (x0 - px1) < gap_threshold or area_curr < min_area * 1.5:
            merged[-1] = [min(px0, x0), min(py0, y0), max(px1, x1), max(py1, y1)]
        else:
            merged.append([x0, y0, x1, y1])

    crops = []
    for x0, y0, x1, y1 in merged:
        pad = max(10, int(max(x1 - x0, y1 - y0) * 0.22))
        box = (max(0, x0 - pad), max(0, y0 - pad), min(rgb.width, x1 + pad), min(rgb.height, y1 + pad))
        crop = rgb.crop(box)
        side = max(crop.size)
        square = Image.new('RGB', (side, side), (255, 255, 255))
        square.paste(crop, ((side - crop.width) // 2, (side - crop.height) // 2))
        crops.append(square)
    return crops


def predict_pil(image, model_choice, auto_crop=True):
    model_file = 'mobilenetv2.keras' if model_choice == 'MobileNetV2' else 'custom_cnn.keras'
    model = load_model(model_file)
    image = image.convert('RGB')
    if auto_crop:
        image = _square_pad(image)
    image = image.resize((128, 128), Image.Resampling.BILINEAR).convert('RGB')
    x = np.asarray(image, dtype=np.float32)[None, ...]
    probs = model.predict(x, verbose=0)[0]
    names = get_classes()
    idx = np.argsort(probs)[::-1][:5]
    return [(names[int(i)], float(probs[int(i)])) for i in idx]


def page_heading(number, label, title, desc):
    st.markdown(
        f"<div class='page-kicker'>{number} · {label}</div>"
        f"<div class='page-title'>{title}</div>"
        f"<div class='page-desc'>{desc}</div>"
        f"<div class='section-rule'></div>",
        unsafe_allow_html=True,
    )


def metric(label, value, note):
    st.markdown(
        f"<div class='metric-card'><div class='metric-label'>{label}</div>"
        f"<div class='metric-value'>{value}</div><div class='metric-note'>{note}</div></div>",
        unsafe_allow_html=True,
    )


classes = get_classes()
if 'nav_page' not in st.session_state:
    st.session_state.nav_page = 'Home'
if 'page_override' in st.session_state:
    st.session_state.nav_page = st.session_state.pop('page_override')

with st.sidebar:
    st.markdown(
        f"<div style='padding:22px 4px 16px'><div style='font-size:22px;font-weight:800;color:{INK}'>"
        f"<span style='color:{ACCENT}'>∑</span> Numera</div>"
        f"<div style='font-size:13px;color:{MUTED}'>Math Symbol Recognition</div></div>",
        unsafe_allow_html=True,
    )
    st.markdown("<div class='section-rule' style='margin:0 0 17px'></div>", unsafe_allow_html=True)
    st.radio(
        'Navigasi',
        ['Home', 'AI Recognition', 'Learn Symbols', 'Practice Quiz', 'Model Analytics', 'About'],
        key='nav_page',
        label_visibility='collapsed',
    )
    st.markdown("<div class='section-rule' style='margin:20px 0'></div>", unsafe_allow_html=True)
    st.markdown(
        f"<div style='font-size:12px;line-height:1.9;color:{MUTED}'>"
        f"<b style='color:{INK}'>Model aktif: 2/2</b><br>MobileNetV2, Custom CNN<br>"
        f"<b style='color:{INK}'>Kelas:</b> 19 simbol</div>",
        unsafe_allow_html=True,
    )

page = st.session_state.nav_page

if page == 'Home':
    left, right = st.columns([1.75, .85], gap='large', vertical_alignment='center')
    with left:
        st.markdown(
            "<div class='page-kicker'>MATH SYMBOL RECOGNITION</div>"
            "<div class='page-title'>Kenali simbol matematika tulisan tangan.</div>"
            "<div class='page-desc'>Tulis digit, operator, atau variabel langsung di kanvas dan bandingkan prediksi "
            "<b>Custom CNN</b> dengan <b>MobileNetV2</b>.</div>",
            unsafe_allow_html=True,
        )
        a, b = st.columns(2)
        with a:
            if st.button('Coba AI Recognition', type='primary', use_container_width=True):
                st.session_state.page_override = 'AI Recognition'
                st.rerun()
        with b:
            if st.button('Mulai Kuis', use_container_width=True):
                st.session_state.page_override = 'Practice Quiz'
                st.rerun()
    with right:
        symbols = ['+', '7', '÷', 'x', '∑', '9', '−', '2', '=']
        cols = st.columns(3)
        for i, s in enumerate(symbols):
            with cols[i % 3]:
                st.markdown(f"<div class='symbol-tile' style='margin-bottom:9px'><div class='symbol'>{s}</div></div>", unsafe_allow_html=True)
    st.write('')
    c = st.columns(4)
    for col, data in zip(c, [('DATASET', '10.071', 'Gambar valid'), ('KELAS', '19', 'Digit, operator, variabel'), ('MODEL', '2', 'CNN & MobileNetV2'), ('AKURASI TERBAIK', '99.21%', 'MobileNetV2')]):
        with col:
            metric(*data)
    st.write('')
    cards = [
        ('01', 'AI Recognition', 'Gambar di kanvas atau unggah foto untuk prediksi top-5.'),
        ('02', 'Learn Symbols', 'Katalog lengkap 19 kelas digit, operator, dan variabel x, y, z.'),
        ('03', 'Practice Quiz', 'Latihan soal aritmatika singkat yang dinilai otomatis oleh AI.'),
        ('04', 'Model Analytics', 'Tabel metrik, kurva training, dan confusion matrix kedua model.'),
    ]
    for start in (0, 2):
        c1, c2 = st.columns(2, gap='large')
        for col, item in zip((c1, c2), cards[start:start + 2]):
            n, t, d = item
            with col:
                st.markdown(
                    f"<div class='panel' style='min-height:104px;margin-bottom:8px'>"
                    f"<span style='display:inline-block;background:{PINK};color:#985B6D;border-radius:6px;"
                    f"padding:3px 8px;font-size:11px;font-weight:800;margin-right:8px'>{n}</span><b>{t}</b>"
                    f"<div class='small-muted' style='margin-top:9px'>{d}</div></div>",
                    unsafe_allow_html=True,
                )
                if st.button(f'Buka {t}', key=f'home_{n}', use_container_width=True):
                    st.session_state.page_override = t
                    st.rerun()

elif page == 'AI Recognition':
    page_heading('01', 'AI RECOGNITION', 'Uji prediksi simbol', 'Gambar simbol di kanvas atau unggah file gambar, pilih arsitektur model, lalu jalankan prediksi.')
    top1, top2, top3 = st.columns([1.2, 1.15, 1])
    with top1:
        st.markdown('**Metode Input**')
        input_mode = st.radio('Metode Input', ['Gambar di Kanvas', 'Upload Gambar'], horizontal=True, label_visibility='collapsed', key='recognition_mode')
    with top2:
        st.markdown('**Pilih Model**')
        model_choice = st.selectbox('Pilih Model', ['MobileNetV2', 'Custom CNN'], label_visibility='collapsed', key='recognition_model')
    with top3:
        st.markdown('**Opsi gambar**')
        auto_crop = st.checkbox('Auto-crop & Center', value=True)
    st.markdown("<div class='section-rule'></div>", unsafe_allow_html=True)
    inp, res = st.columns([1, 1.08], gap='large')
    image_to_predict = None
    with inp:
        st.markdown("<div class='panel-title'>Area Input</div>", unsafe_allow_html=True)
        if input_mode == 'Gambar di Kanvas':
            try:
                from streamlit_drawable_canvas import st_canvas
                canvas = st_canvas(
                    fill_color='#FFFFFF', stroke_width=8, stroke_color='#171717',
                    background_color='#FFFFFF', height=300, width=440,
                    drawing_mode='freedraw', key='symbol_canvas', return_image_data=True,
                )
                if canvas.image_data is not None and np.any(canvas.image_data[:, :, :3] < 245):
                    image_to_predict = Image.fromarray(canvas.image_data.astype('uint8'), 'RGBA').convert('RGB')
            except ImportError:
                st.warning('Komponen kanvas belum terpasang. Jalankan pip install streamlit-drawable-canvas atau gunakan Upload Gambar.')
        else:
            uploaded = st.file_uploader('Pilih gambar simbol', type=['png', 'jpg', 'jpeg', 'bmp'], key='recognition_upload')
            if uploaded:
                image_to_predict = Image.open(uploaded).convert('RGB')
                st.image(image_to_predict, use_container_width=True)
        if st.button('Prediksi Simbol', type='primary', use_container_width=True):
            if image_to_predict is None:
                st.warning('Gambar belum tersedia. Gambar simbol terlebih dahulu.')
            else:
                try:
                    st.session_state.recognition_prediction = predict_pil(image_to_predict, model_choice, auto_crop)
                    st.session_state.recognition_model_used = model_choice
                except Exception as e:
                    st.error(f'Prediksi gagal: {e}')
        if st.button('Bersihkan Area', use_container_width=True):
            st.session_state.pop('recognition_prediction', None)
            st.session_state.pop('symbol_canvas', None)
            st.rerun()
    with res:
        st.markdown("<div class='panel-title'>Hasil Prediksi</div>", unsafe_allow_html=True)
        pred = st.session_state.get('recognition_prediction')
        if pred:
            st.markdown(f"<div class='small-muted'>Model: <b>{st.session_state.get('recognition_model_used', '')}</b></div>", unsafe_allow_html=True)
            for name, score in pred:
                label = {'add': '+', 'sub': '−', 'mul': '×', 'div': '÷', 'eq': '='}.get(name, name)
                st.markdown(f"<div style='display:flex;justify-content:space-between;margin-top:15px'><b style='font-size:18px'>{label}</b><b>{score*100:.2f}%</b></div>", unsafe_allow_html=True)
                st.progress(score)
        else:
            st.markdown("<div style='min-height:220px;display:flex;align-items:center;justify-content:center;text-align:center;color:#81756F'><div><b style='color:#302827'>Belum ada prediksi</b><br><span style='font-size:13px'>Gambar simbol di sebelah kiri, lalu klik <b>Prediksi Simbol</b>.</span></div></div>", unsafe_allow_html=True)

elif page == 'Practice Quiz':
    page_heading('03', 'PRACTICE QUIZ', 'Latihan soal singkat', 'Jawab soal di bawah dengan menggambar angka (1 atau 2 digit didukung), lalu cek penilaian dari model.')
    questions = [
        ('2 + 3 = ?', 5), ('8 − 3 = ?', 5), ('3 × 4 = ?', 12), ('18 ÷ 3 = ?', 6),
        ('7 + 6 = ?', 13), ('15 − 8 = ?', 7), ('5 × 5 = ?', 25), ('24 ÷ 4 = ?', 6),
        ('9 + 8 = ?', 17), ('20 − 9 = ?', 11),
    ]
    idx = st.session_state.get('quiz_index', 0)
    score = st.session_state.get('quiz_score', 0)
    attempts = st.session_state.get('quiz_attempts', 0)
    c = st.columns(3)
    with c[0]:
        metric('SKOR', str(score), 'Jawaban benar')
    with c[1]:
        metric('PERCOBAAN', str(attempts), 'Total cek')
    with c[2]:
        metric('SOAL', f'{idx+1}/10', 'Urutan aktif')
    q, answer = questions[idx]
    st.markdown(f"<div class='question-card'><div class='question-kicker'>PERTANYAAN</div><div class='question-text'>{q}</div></div>", unsafe_allow_html=True)
    left, right = st.columns([1, 1], gap='large')
    with left:
        st.markdown("<div class='panel-title'>Gambar jawaban</div>", unsafe_allow_html=True)
        try:
            from streamlit_drawable_canvas import st_canvas
            quiz_canvas = st_canvas(
                fill_color='#FFFFFF', stroke_width=8, stroke_color='#171717',
                background_color='#FFFFFF', height=230, width=380,
                drawing_mode='freedraw', key=f'quiz_canvas_{idx}_{attempts}', return_image_data=True,
            )
            quiz_img = None
            if quiz_canvas.image_data is not None and np.any(quiz_canvas.image_data[:, :, :3] < 245):
                quiz_img = Image.fromarray(quiz_canvas.image_data.astype('uint8'), 'RGBA').convert('RGB')
        except ImportError:
            st.warning('Komponen kanvas belum terpasang. Jalankan pip install streamlit-drawable-canvas.')
            quiz_img = None
    with right:
        st.markdown("<div class='panel-title'>Penilaian</div>", unsafe_allow_html=True)
        quiz_model = st.selectbox('Model Penilai', ['MobileNetV2', 'Custom CNN'], key='quiz_model')
        if st.button('Cek Jawaban', type='primary', use_container_width=True):
            if quiz_img is None:
                st.warning('Gambar jawaban belum dibuat.')
            else:
                try:
                    parts = split_digits_image(quiz_img)
                    preds = [predict_pil(part, quiz_model, auto_crop=False)[0] for part in parts]
                    combined_label = ''.join(
                        {'add': '+', 'sub': '−', 'mul': '×', 'div': '÷'}.get(lbl, lbl) for lbl, _ in preds
                    )
                    avg_conf = float(np.mean([conf for _, conf in preds]))
                    detail_parts = ', '.join(f"{lbl} ({conf*100:.1f}%)" for lbl, conf in preds)
                    expected = str(answer)
                    st.session_state.quiz_attempts = attempts + 1
                    if combined_label == expected:
                        st.session_state.quiz_score = score + 1
                        st.markdown(
                            f"<div class='quiz-result quiz-result-success'>"
                            f"<strong>Benar!</strong> Model membaca {combined_label} (rata-rata {avg_conf*100:.2f}% · {detail_parts})."
                            f"</div>",
                            unsafe_allow_html=True,
                        )
                    else:
                        st.markdown(
                            f"<div class='quiz-result quiz-result-wrong'>"
                            f"<strong>Belum tepat.</strong> Model membaca {combined_label} (rata-rata {avg_conf*100:.2f}% · {detail_parts}). "
                            f"Jawaban yang diharapkan: {expected}."
                            f"</div>",
                            unsafe_allow_html=True,
                        )
                except Exception as e:
                    st.error(f'Penilaian gagal: {e}')
        if st.button('Soal Berikutnya', use_container_width=True):
            st.session_state.quiz_index = (idx + 1) % len(questions)
            st.rerun()
        if st.button('Ulangi Kuis', use_container_width=True):
            for k in ['quiz_index', 'quiz_score', 'quiz_attempts']:
                st.session_state.pop(k, None)
            st.rerun()

elif page == 'Learn Symbols':
    page_heading('02', 'LEARN SYMBOLS', 'Kenali setiap simbol', 'Katalog kelas yang dapat dikenali oleh model Numera.')
    pretty = {'add': '+', 'dec': '.', 'div': '÷', 'eq': '=', 'mul': '×', 'sub': '−'}
    descriptions = {'add': 'Penjumlahan', 'dec': 'Desimal', 'div': 'Pembagian', 'eq': 'Sama dengan', 'mul': 'Perkalian', 'sub': 'Pengurangan'}
    cols = st.columns(5)
    for i, name in enumerate(classes):
        symbol = pretty.get(name, name)
        with cols[i % 5]:
            st.markdown(
                f"<div class='symbol-tile' style='margin-bottom:12px'><div class='symbol'>{symbol}</div>"
                f"<div class='small-muted'>{descriptions.get(name, 'Digit' if str(name).isdigit() else 'Variabel')}</div>"
                f"<div style='font-size:11px;color:#948780'>{name}</div></div>",
                unsafe_allow_html=True,
            )

elif page == 'Model Analytics':
    page_heading('04', 'MODEL ANALYTICS', 'Performa model', 'Perbandingan performa kedua model berdasarkan hasil evaluasi pada test set.')
    csv = RESULT_DIR / 'model_comparison.csv'
    if csv.exists():
        df = pd.read_csv(csv)
        show = df.copy()
        for col in ['Accuracy', 'Macro Precision', 'Macro Recall', 'Macro F1-score']:
            if col in show:
                show[col] = (show[col] * 100).map(lambda x: f'{x:.2f}%')
        st.dataframe(show, use_container_width=True, hide_index=True)
        st.markdown("<div class='section-rule'></div>", unsafe_allow_html=True)
        st.subheader('Perbandingan metrik')
        raw = pd.read_csv(csv).set_index('Model')
        metric_cols = [x for x in ['Accuracy', 'Macro Precision', 'Macro Recall', 'Macro F1-score'] if x in raw.columns]
        if metric_cols:
            st.bar_chart(raw[metric_cols].T)
    for title, filename in [
        ('Kurva training Custom CNN', 'curve_custom_cnn.png'),
        ('Kurva training MobileNetV2', 'curve_mobilenetv2.png'),
        ('Confusion matrix Custom CNN', 'confusion_matrix_custom_cnn.png'),
        ('Confusion matrix MobileNetV2', 'confusion_matrix_mobilenetv2.png'),
        ('Prediksi sampel test', 'random_test_predictions.png'),
    ]:
        p = RESULT_DIR / filename
        if p.exists():
            with st.expander(title):
                st.image(str(p), use_container_width=True)

else:
    page_heading('05', 'ABOUT NUMERA', 'Tentang Numera', 'Pengenalan simbol matematika tulisan tangan berbasis deep learning.')
    st.markdown(
        "<div class='panel'><b>Numera</b> adalah aplikasi pengenalan simbol matematika tulisan tangan berbasis deep learning. "
        "Proyek ini membandingkan Custom CNN dan MobileNetV2 pada dataset Handwritten Math Symbols.<br><br>"
        "<b>Cakupan kelas:</b> 10 digit, operator matematika, dan variabel x, y, z.<br>"
        "<b>Ukuran input model:</b> 128 × 128 piksel.<br>"
        "<b>Model:</b> Custom CNN dan MobileNetV2.</div>",
        unsafe_allow_html=True,
    )
