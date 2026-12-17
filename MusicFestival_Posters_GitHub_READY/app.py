"""MusicFestival Posters: alpha-прототип поиска визуальных референсов."""

from __future__ import annotations

import html
import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import gradio as gr
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

BASE_DIR = Path(__file__).resolve().parent

# Поддерживаются обе структуры: файлы в корне репозитория и каталоги data/assets.
CATALOG_CANDIDATES = (BASE_DIR / "data" / "posters.json", BASE_DIR / "posters.json")
CATALOG_PATH = next((path for path in CATALOG_CANDIDATES if path.is_file()), CATALOG_CANDIDATES[0])

ASSET_CANDIDATES = (BASE_DIR / "assets", BASE_DIR)
ASSET_DIR = next(
    (path for path in ASSET_CANDIDATES if all((path / f"F{i:03d}.jpg").is_file() for i in range(1, 11))),
    ASSET_CANDIDATES[0],
)

FEEDBACK_PATH = BASE_DIR / "feedback.jsonl"
ALLOWED_RIGHTS = {"generated_demo_asset"}
MIN_SIMILARITY = 0.10  # Эвристический порог для учебного каталога из 10 макетов.

# Ручной словарь связывает часть русских формулировок с терминами каталога.
SYNONYM_MAP = {
    # Jazz
    "джаз": "jazz", "джазовый": "jazz", "джазовая": "jazz", "джазовое": "jazz",
    "саксофон": "saxophone", "саксофона": "saxophone", "саксофоном": "saxophone",
    "духовые": "brass", "импровизация": "improvisation", "золотой": "gold", "золотая": "gold",
    # Electronic / synthwave
    "электроника": "electronic", "электронный": "electronic", "электронная": "electronic",
    "электронную": "electronic", "синтвейв": "synthwave", "неон": "neon", "неоновый": "neon",
    "неоновая": "neon", "цифровой": "digital", "ночной": "night", "танцевальный": "dance",
    "будущий": "futuristic", "футуристичный": "futuristic", "синий": "blue", "синяя": "blue",
    "голубой": "cyan", "голубая": "cyan", "розовый": "pink", "розовая": "pink",
    # Folk / nature
    "фолк": "folk", "народный": "folk", "народная": "folk", "инди": "indie",
    "акустика": "acoustic", "акустический": "acoustic", "акустическая": "acoustic",
    "лес": "forest", "лесной": "forest", "лесная": "forest", "природа": "nature",
    "природный": "nature", "цветы": "flowers", "цветочный": "flowers", "спокойный": "calm",
    "спокойная": "calm", "зеленый": "green", "зелёный": "green", "желтый": "yellow", "жёлтый": "yellow",
    # Classical / minimal
    "классика": "classical", "классический": "classical", "классическая": "classical",
    "академический": "classical", "оркестр": "orchestra", "фортепиано": "piano",
    "пианино": "piano", "клавиши": "keys", "минимализм": "minimal", "минималистичный": "minimal",
    "минималистичная": "minimal", "геометрия": "geometry", "геометрический": "geometry",
    "монохром": "monochrome", "элегантный": "elegant",
    # Techno / industrial
    "техно": "techno", "индустриальный": "industrial", "индустриальная": "industrial",
    "брутализм": "brutalist", "бруталистский": "brutalist", "андеграунд": "underground",
    "красный": "red", "красная": "red", "черный": "black", "чёрный": "black", "черная": "black",
    "чёрная": "black", "кремовый": "cream",
    # Tropical / reggae
    "регги": "reggae", "тропики": "tropical", "тропический": "tropical", "тропическая": "tropical",
    "остров": "island", "островной": "island", "карибский": "caribbean", "закат": "sunset",
    "пальмы": "palm", "пальма": "palm", "пляж": "beach", "летний": "summer", "летняя": "summer",
    "бирюзовый": "teal", "бирюзовая": "teal", "оранжевый": "orange", "оранжевая": "orange",
    # Rock
    "рок": "rock", "гитара": "guitar", "гитарный": "guitar", "концерт": "concert",
    "сцена": "stage", "прожекторы": "stage", "толпа": "crowd", "альтернативный": "alternative",
    # Ambient
    "эмбиент": "ambient", "даунтемпо": "downtempo", "луна": "moon", "лунный": "moon",
    "море": "ocean", "морской": "ocean", "волны": "waves", "медитативный": "meditative",
    "мечтательный": "dreamy", "фиолетовый": "violet", "фиолетовая": "violet",
    # Hip-hop
    "хипхоп": "hiphop", "хип": "hiphop", "хоп": "hiphop", "рэп": "rap", "рэпер": "rap",
    "уличный": "urban", "уличная": "urban", "городской": "urban", "городская": "urban",
    "микрофон": "microphone", "граффити": "graffiti", "коллаж": "collage",
    # World music
    "мировая": "world", "мировой": "world", "культуры": "culture", "культура": "culture",
    "ритмы": "rhythms", "ритмический": "rhythms", "орнамент": "patterns", "узоры": "patterns",
    "яркий": "colorful", "яркая": "colorful", "насыщенный": "colorful",
}


def tokenize(text: str) -> list[str]:
    text = str(text).lower().replace("ё", "е")
    return re.findall(r"[a-z0-9]+|[а-я]+", text)


def normalize_query(query: str) -> str:
    return " ".join(SYNONYM_MAP.get(token, token) for token in tokenize(query))


def make_search_document(poster: dict[str, Any]) -> str:
    tags = " ".join(poster.get("tags", []))
    # Жанр и теги повторяются, чтобы немного усилить их вклад в ранжирование.
    parts = [
        poster.get("genre", ""), poster.get("genre", ""),
        tags, tags,
        poster.get("mood", ""), poster.get("visual_style", ""),
        poster.get("palette", ""), poster.get("description", ""),
        poster.get("prompt", ""),
    ]
    return " ".join(parts)


class SearchEngine:
    """TF-IDF-поиск по текстовым метаданным каталога."""

    def __init__(self, catalog_path: Path = CATALOG_PATH, asset_dir: Path = ASSET_DIR):
        if not catalog_path.exists():
            raise FileNotFoundError(f"Не найден каталог: {catalog_path}")

        self.posters = json.loads(catalog_path.read_text(encoding="utf-8"))
        for poster in self.posters:
            poster["image_path"] = str(asset_dir / f"{poster['id']}.jpg")
            if not Path(poster["image_path"]).is_file():
                raise FileNotFoundError(f"Не найден файл афиши: {poster['image_path']}")

        self.searchable_posters = [
            poster for poster in self.posters
            if poster.get("allowed_for_demo") is True
            and poster.get("rights_status") in ALLOWED_RIGHTS
        ]
        if not self.searchable_posters:
            raise ValueError("После фильтра допуска не осталось карточек для поиска.")

        corpus = [make_search_document(poster) for poster in self.searchable_posters]
        self.vectorizer = TfidfVectorizer(
            ngram_range=(1, 2), min_df=1, sublinear_tf=True,
            token_pattern=r"(?u)\b\w+\b",
        )
        self.document_matrix = self.vectorizer.fit_transform(corpus)
        self.poster_by_id = {poster["id"]: poster for poster in self.searchable_posters}

    def search(self, query: str, top_k: int = 3) -> dict[str, Any]:
        query = str(query or "").strip()
        if not query:
            return {
                "status": "empty_query", "mode": None, "normalized_query": "",
                "results": [], "message": "Введите описание афиши.",
            }

        top_k = max(1, min(int(top_k), 3))
        normalized = normalize_query(query)
        modes_to_try = [("словарь синонимов", normalized)]
        if normalized.lower() != query.lower():
            modes_to_try.append(("буквальный fallback", query))

        best_scores = None
        best_mode = None
        for mode, text in modes_to_try:
            query_vector = self.vectorizer.transform([text])
            if query_vector.nnz == 0:
                continue
            scores = cosine_similarity(query_vector, self.document_matrix).ravel()
            if best_scores is None or float(scores.max()) > float(best_scores.max()):
                best_scores = scores
                best_mode = mode

        if best_scores is None or float(best_scores.max()) < MIN_SIMILARITY:
            return {
                "status": "no_matches", "mode": best_mode,
                "normalized_query": normalized, "results": [],
                "message": (
                    "Подходящих карточек не найдено. Попробуйте уточнить жанр, "
                    "настроение, цвет или визуальный стиль."
                ),
            }

        order = np.argsort(-best_scores)[:top_k]
        results = []
        for index in order:
            score = float(best_scores[index])
            if score < MIN_SIMILARITY:
                continue
            poster = self.searchable_posters[int(index)]
            results.append({**poster, "score": score})

        if not results:
            return {
                "status": "no_matches", "mode": best_mode,
                "normalized_query": normalized, "results": [],
                "message": "Подходящих карточек не найдено.",
            }

        return {
            "status": "ok", "mode": best_mode,
            "normalized_query": normalized, "results": results,
            "message": f"Найдено карточек: {len(results)}. Режим: {best_mode}.",
        }


ENGINE = SearchEngine()


def save_feedback(query: str, poster_id: str, comment: str = "") -> str:
    """Сохраняет выбор локально; модель автоматически не обновляется."""
    query = str(query or "").strip()
    if not query:
        return "Сначала выполните поиск."
    if not poster_id or poster_id not in ENGINE.poster_by_id:
        return "Сначала выберите карточку из результатов."

    record = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "query": query,
        "poster_id": poster_id,
        "action": "saved_reference",
        "comment": str(comment or "").strip(),
        "review_status": "pending_review",
        "model_updated": False,
    }
    with FEEDBACK_PATH.open("a", encoding="utf-8") as feedback_file:
        feedback_file.write(json.dumps(record, ensure_ascii=False) + "\n")

    return (
        f"Выбор {poster_id} сохранён. Статус: `pending_review`. "
        "Модель автоматически не обновлялась (`model_updated=false`)."
    )


def ui_search(query: str, top_k: int):
    result = ENGINE.search(query, int(top_k))
    if result["status"] != "ok":
        status = f"**{result['status']}**  \n{result['message']}"
        return [], status, gr.Dropdown(choices=[], value=None, interactive=True), ""

    gallery_items = []
    choices = []
    for poster in result["results"]:
        caption = f"{poster['name']} | {poster['genre']} | similarity={poster['score']:.3f}"
        gallery_items.append((poster["image_path"], caption))
        choices.append((f"{poster['id']} — {poster['name']}", poster["id"]))

    normalized_safe = html.escape(result["normalized_query"])
    status = (
        f"**Найдено: {len(gallery_items)}**  \n"
        f"Режим: `{result['mode']}`  \n"
        f"Нормализованный запрос: `{normalized_safe}`  \n\n"
        "Оценка сходства не является вероятностью релевантности."
    )
    dropdown = gr.Dropdown(choices=choices, value=choices[0][1], interactive=True)
    return gallery_items, status, dropdown, ""


def ui_details(poster_id: str | None) -> str:
    if not poster_id or poster_id not in ENGINE.poster_by_id:
        return "Выберите карточку из списка результатов."
    poster = ENGINE.poster_by_id[poster_id]
    return (
        f"### {poster['name']}\n"
        f"**Жанр:** {poster['genre']}  \n"
        f"**Настроение:** {poster['mood']}  \n"
        f"**Стиль:** {poster['visual_style']}  \n"
        f"**Палитра:** {poster['palette']}  \n"
        f"**Описание:** {poster['description']}  \n"
        f"**Статус:** `{poster['rights_status']}` (демонстрация)"
    )


CSS = """
.gradio-container {max-width: 1440px !important; margin: auto !important;}
#app-title {margin-bottom: 0.25rem;}
#app-subtitle {color: #a9a5b8; margin-top: 0;}
.primary-search button {background: linear-gradient(90deg, #6d42e8, #a855f7) !important; border: 0 !important;}
footer {display: none !important;}
"""


def create_demo() -> gr.Blocks:
    theme = gr.themes.Soft(primary_hue="violet", secondary_hue="purple", neutral_hue="slate")
    with gr.Blocks(title="MusicFestival Posters | Alpha") as demo:
        gr.Markdown("# MusicFestival Posters", elem_id="app-title")
        gr.Markdown(
            "Поиск визуальных референсов музыкальных фестивалей по текстовому описанию. "
            "Учебный каталог содержит 10 демонстрационных макетов.",
            elem_id="app-subtitle",
        )
        with gr.Row():
            with gr.Column(scale=3):
                query_input = gr.Textbox(
                    label="Опишите нужную афишу",
                    placeholder="Например: джазовая афиша с саксофоном и золотой палитрой",
                    lines=2,
                )
                top_k_input = gr.Slider(1, 3, value=3, step=1, label="Количество результатов")
                search_button = gr.Button("Найти референсы", variant="primary", elem_classes="primary-search")
                gr.Examples(
                    examples=[
                        ["джазовая афиша с саксофоном и золотой палитрой"],
                        ["неоновая электронная афиша в синем и розовом"],
                        ["спокойный эмбиент, ночь, море и луна"],
                        ["яркий фестиваль мировой музыки с ритмическими узорами"],
                        ["техно, индустриальная геометрия, красный и черный"],
                    ],
                    inputs=query_input,
                    label="Примеры запросов",
                )
            with gr.Column(scale=4):
                status_output = gr.Markdown("Введите запрос и нажмите «Найти референсы».")
                gallery_output = gr.Gallery(
                    label="Подходящие визуальные референсы",
                    columns=3,
                    height=560,
                    object_fit="contain",
                    preview=True,
                )

        with gr.Row():
            with gr.Column():
                selected_output = gr.Dropdown(label="Выберите найденную карточку", choices=[], interactive=True)
                details_output = gr.Markdown("Описание выбранной карточки появится здесь.")
            with gr.Column():
                note_input = gr.Textbox(label="Комментарий к выбору (необязательно)", lines=3)
                save_button = gr.Button("Сохранить выбор")
                feedback_status = gr.Markdown()

        search_button.click(
            ui_search,
            inputs=[query_input, top_k_input],
            outputs=[gallery_output, status_output, selected_output, feedback_status],
        )
        query_input.submit(
            ui_search,
            inputs=[query_input, top_k_input],
            outputs=[gallery_output, status_output, selected_output, feedback_status],
        )
        selected_output.change(ui_details, inputs=selected_output, outputs=details_output)
        save_button.click(
            save_feedback,
            inputs=[query_input, selected_output, note_input],
            outputs=feedback_status,
        )
    return demo


if __name__ == "__main__":
    app = create_demo()
    share = os.getenv("GRADIO_SHARE", "false").strip().lower() in {"1", "true", "yes"}
    port = int(os.getenv("PORT", "7860"))
    print(f"Каталог загружен: {len(ENGINE.searchable_posters)} из {len(ENGINE.posters)} афиш")
    print(f"Feedback будет сохраняться в: {FEEDBACK_PATH}")
    app.launch(
        server_name="127.0.0.1", server_port=port, share=share, inbrowser=True,
        theme=gr.themes.Soft(primary_hue="violet", secondary_hue="purple", neutral_hue="slate"),
        css=CSS,
    )
