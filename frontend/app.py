from __future__ import annotations

import os
from io import BytesIO
from typing import Any
import math
import httpx
import streamlit as st
from PIL import Image, ImageDraw, ImageFile, UnidentifiedImageError
from streamlit_image_coordinates import streamlit_image_coordinates
from mplsoccer import VerticalPitch

GOAL_X = 120.0
GOAL_Y_CENTER = 40.0
API_BASE_URL = os.getenv("API_BASE_URL", "http://127.0.0.1:8000")
ANALYSIS_TIMEOUT_SECONDS = 120.0
# One StatsBomb pitch unit is one yard; must match
# api/app/services/coordinate_transform.py.
METERS_PER_STATSBOMB_UNIT = 0.9144

BODY_PARTS = ("Head", "Left Foot", "Right Foot", "Other")
SHOT_TYPES = ("Corner", "Free Kick", "Open Play", "Penalty")
SHOT_TECHNIQUES = (
    "Backheel",
    "Diving Header",
    "Half Volley",
    "Lob",
    "Normal",
    "Overhead Kick",
    "Volley",
)
PLAY_PATTERNS = (
    "From Corner",
    "From Counter",
    "From Free Kick",
    "From Goal Kick",
    "From Keeper",
    "From Kick Off",
    "From Throw In",
    "Other",
    "Regular Play",
)

ANALYSIS_STATE_KEYS = (
    "analysis_result",
    "final_result",
    "image_bytes",
    "image_name",
    "image_type",
    "last_selection_time",
    "manual_bbox",
    "request_data",
)


def clear_analysis_state() -> None:
    """Remove results that no longer belong to the selected image."""

    for key in ANALYSIS_STATE_KEYS:
        st.session_state.pop(key, None)
    st.session_state["selector_version"] = (
        st.session_state.get("selector_version", 0) + 1
    )


def request_analysis(
    *,
    image_name: str,
    image_bytes: bytes,
    image_type: str,
    metadata: dict[str, str],
    manual_bbox: list[float] | None = None,
) -> dict[str, Any]:
    """Send one automatic or manually corrected analysis request."""

    request_data = metadata.copy()
    if manual_bbox is not None:
        request_data.update(
            {
                "ball_x1": str(manual_bbox[0]),
                "ball_y1": str(manual_bbox[1]),
                "ball_x2": str(manual_bbox[2]),
                "ball_y2": str(manual_bbox[3]),
            }
        )

    response = httpx.post(
        f"{API_BASE_URL}/analyze",
        files={"image": (image_name, image_bytes, image_type)},
        data=request_data,
        timeout=ANALYSIS_TIMEOUT_SECONDS,
    )
    response.raise_for_status()
    return response.json()


def display_request_error(error: httpx.HTTPError, action: str) -> None:
    """Show a readable API or connection error in the interface."""

    if isinstance(error, httpx.HTTPStatusError):
        st.error(
            f"{action} failed with status "
            f"{error.response.status_code}: {error.response.text}"
        )
    else:
        st.error(f"Could not connect to the API: {error}")


def is_ball_not_detected(error: httpx.HTTPError) -> bool:
    """Tell whether the API rejected the frame only for lack of a ball detection."""

    if not isinstance(error, httpx.HTTPStatusError):
        return False
    try:
        payload = error.response.json()
    except ValueError:
        return False
    if not isinstance(payload, dict) or not isinstance(payload.get("error"), dict):
        return False
    return payload["error"].get("code") == "BALL_NOT_DETECTED"


def render_metadata_form() -> tuple[bool, dict[str, str]]:
    """Render shot inputs and return API-ready form values."""

    with st.sidebar:
        st.header("Shot metadata")
        with st.form("shot_metadata_form"):
            goal_side = st.selectbox("Goal side", ("right", "left"))
            minute = st.number_input(
                "Minute",
                min_value=0,
                max_value=130,
                step=1,
            )
            second = st.number_input(
                "Second",
                min_value=0,
                max_value=59,
                step=1,
            )
            shot_body_part = st.selectbox("Body part", BODY_PARTS)
            shot_type = st.selectbox("Shot type", SHOT_TYPES)
            shot_technique = st.selectbox(
                "Shot technique",
                SHOT_TECHNIQUES,
            )
            play_pattern = st.radio("Play pattern", PLAY_PATTERNS)
            under_pressure = st.checkbox("Under pressure")
            submitted = st.form_submit_button("Analyze shot")

    metadata = {
        "goal_side": goal_side,
        "minute": str(minute),
        "second": str(second),
        "shot_body_part": shot_body_part,
        "shot_type": shot_type,
        "shot_technique": shot_technique,
        "play_pattern": play_pattern,
        "under_pressure": str(under_pressure).lower(),
    }
    return submitted, metadata


def store_initial_analysis(
    *,
    result: dict[str, Any] | None,
    image_name: str,
    image_bytes: bytes,
    image_type: str,
    metadata: dict[str, str],
) -> None:
    """Store everything needed to verify or correct one analysis.

    A result of None means automatic detection found no ball."""

    clear_analysis_state()
    st.session_state["analysis_result"] = result
    st.session_state["image_bytes"] = image_bytes
    st.session_state["image_name"] = image_name
    st.session_state["image_type"] = image_type
    st.session_state["request_data"] = metadata.copy()


def load_rgb_image(image_bytes: bytes) -> Image.Image:
    """Build an independent RGB image from uploaded bytes."""

    return Image.open(BytesIO(image_bytes)).convert("RGB")


def build_annotated_image(
    image_bytes: bytes,
    automatic_bbox: list[float] | None,
    manual_bbox: list[float] | None,
) -> Image.Image:
    """Draw the automatic and manual ball selections that exist."""

    annotated_image = load_rgb_image(image_bytes)
    draw = ImageDraw.Draw(annotated_image)
    if automatic_bbox is not None:
        draw.rectangle(automatic_bbox, outline="lime", width=4)
    if manual_bbox is not None:
        draw.rectangle(manual_bbox, outline="red", width=4)
    return annotated_image


def selection_to_original_bbox(
    selection: dict[str, Any],
    original_size: tuple[int, int],
) -> list[float] | None:
    """Map a browser-sized drag selection back to original image pixels."""

    displayed_width = float(selection["width"])
    displayed_height = float(selection["height"])
    if displayed_width <= 0.0 or displayed_height <= 0.0:
        return None

    original_width, original_height = original_size
    scale_x = original_width / displayed_width
    scale_y = original_height / displayed_height

    x1 = float(selection["x1"]) * scale_x
    y1 = float(selection["y1"]) * scale_y
    x2 = float(selection["x2"]) * scale_x
    y2 = float(selection["y2"]) * scale_y

    left, right = sorted((x1, x2))
    top, bottom = sorted((y1, y2))
    left = max(0.0, min(left, float(original_width)))
    right = max(0.0, min(right, float(original_width)))
    top = max(0.0, min(top, float(original_height)))
    bottom = max(0.0, min(bottom, float(original_height)))

    if left >= right or top >= bottom:
        return None
    return [left, top, right, bottom]


def render_detection_verification(result) -> None:
    """Render detection overlays and process the user's decision."""

    image_bytes = st.session_state["image_bytes"]
    automatic_bbox = None if result is None else result["ball_detection"]["bbox"]
    manual_bbox = st.session_state.get("manual_bbox")
    annotated_image = build_annotated_image(
        image_bytes,
        automatic_bbox,
        manual_bbox,
    )

    if result is None:
        st.subheader("Mark the ball manually")
        st.warning(
            "The ball was not detected automatically. "
            "Drag a rectangle around the ball to continue."
        )
    else:
        st.subheader("Verify ball detection")
        st.caption(
            "Green rectangle: automatic detection. "
            "Drag a new rectangle if the detection is incorrect."
        )
    selection = streamlit_image_coordinates(
        annotated_image,
        key=(
            "ball_selector_"
            f"{st.session_state.get('selector_version', 0)}"
        ),
        use_column_width="always",
        click_and_drag=True,
        cursor="crosshair",
    )

    if selection is not None:
        selection_time = selection.get("unix_time")
        if selection_time != st.session_state.get("last_selection_time"):
            st.session_state["last_selection_time"] = selection_time
            selected_bbox = selection_to_original_bbox(
                selection,
                annotated_image.size,
            )
            if selected_bbox is None:
                st.error("Draw a rectangle with a non-zero size.")
            else:
                st.session_state["manual_bbox"] = selected_bbox
                st.session_state.pop("final_result", None)
                st.rerun()

    accept_column, manual_column = st.columns(2)
    with accept_column:
        accept_automatic = st.button(
            "Accept automatic detection",
            disabled=result is None,
            use_container_width=True,
        )
    with manual_column:
        use_manual = st.button(
            "Use manual selection",
            disabled=manual_bbox is None,
            use_container_width=True,
        )

    if accept_automatic:
        st.session_state["final_result"] = result
        st.success("Automatic detection accepted.")

    if use_manual and manual_bbox is not None:
        try:
            with st.spinner("Recalculating xG..."):
                corrected_result = request_analysis(
                    image_name=st.session_state["image_name"],
                    image_bytes=image_bytes,
                    image_type=st.session_state["image_type"],
                    metadata=st.session_state["request_data"],
                    manual_bbox=manual_bbox,
                )
        except httpx.HTTPError as error:
            display_request_error(error, "Correction")
        else:
            st.session_state["final_result"] = corrected_result
            st.success("Manual selection accepted.")

    if result is not None:
        with st.expander("Automatic API response"):
            st.json(result)


def render_final_result(result) -> None:
    """Render the accepted automatic or corrected prediction."""

    st.subheader("Final prediction")
    distance_m = (
        result["geometry"]["distance_to_goal"] * METERS_PER_STATSBOMB_UNIT
    )
    col1,col2,col3 = st.columns(3)
    col1.metric("xG Value", round(result["prediction"]["xg"],4), border=True)
    col2.metric("Distance [m]", round(distance_m,2), border=True)
    col3.metric("Shot angle [°]", round(math.degrees(result["geometry"]["angle_to_goal"]),3), border=True)
    col4,col5,col6,col7 = st.columns(4)
    col4.metric("StatsBomb X position ", round(result["position"]["statsbomb_x"],2), border=True)
    col5.metric("StatsBomb Y position ", round(result["position"]["statsbomb_y"],2), border=True)
    col6.metric("Ball detection source", result["ball_detection"]["source"], border=True)
    col7.metric("Confidence","N/A" if result["ball_detection"]["confidence"] is None else round(result["ball_detection"]["confidence"],3), border=True)
    with st.expander("JSON Results"):
        st.json(result)

def render_shot_image(x: float, y: float) -> None:
    """Render a football pitch representation showing the line and the angle of the shot.

    Args:
        x (float): X coordinates.
        y (float): Y coordinates.
    """    
    pitch = VerticalPitch(pitch_color='#22312b', line_color='#c7d5cc', 
                          half=True, goal_type='box')
    fig, ax = pitch.draw()
    pitch.scatter(x=x, y=y, marker='football', 
                  ax=ax, s=200)
    pitch.goal_angle(x=x, y=y, ax=ax, 
                     alpha=0.2, color='#cb5a4c')
    pitch.lines(xstart=x, xend=GOAL_X,
                ystart=y, yend=GOAL_Y_CENTER,
                color='#cb5a4c', ax=ax, lw=1.0
                )
    st.pyplot(fig, clear_figure=True, width=600)
    st.caption("Shot visualization on the pitch")

def calculator_page():
    st.title("Expected Goals Calculator")
    st.write(
        "Upload a shot frame, fill in the metadata, verify the ball position and calculate xG."
    )

    if st.button("Check API connection"):
        try:
            response = httpx.get(f"{API_BASE_URL}/health", timeout=5.0)
            response.raise_for_status()
        except httpx.HTTPError as error:
            display_request_error(error, "Connection check")
        else:
            st.success("API connection successful.")

    uploaded_file = st.file_uploader(
        "Upload shot frame",
        type=("jpg", "jpeg", "png"),
        max_upload_size=10,
        accept_multiple_files=False,
        on_change=clear_analysis_state,
    )
    submitted, metadata = render_metadata_form()

    if uploaded_file is not None and "analysis_result" not in st.session_state:
        try:
            preview_image = load_rgb_image(uploaded_file.getvalue())
        except (OSError, UnidentifiedImageError):
            st.error("The uploaded file is not a valid image.")
        else:
            st.image(
                preview_image,
                caption="Uploaded shot frame",
                width="stretch",
            )

    if submitted:
        if uploaded_file is None:
            st.error("Upload an image before starting the analysis.")
        else:
            image_bytes = uploaded_file.getvalue()
            try:
                with st.spinner("Analyzing shot..."):
                    result = request_analysis(
                        image_name=uploaded_file.name,
                        image_bytes=image_bytes,
                        image_type=uploaded_file.type,
                        metadata=metadata,
                    )
            except httpx.HTTPError as error:
                if is_ball_not_detected(error):
                    store_initial_analysis(
                        result=None,
                        image_name=uploaded_file.name,
                        image_bytes=image_bytes,
                        image_type=uploaded_file.type,
                        metadata=metadata,
                    )
                else:
                    display_request_error(error, "Analysis")
            else:
                store_initial_analysis(
                    result=result,
                    image_name=uploaded_file.name,
                    image_bytes=image_bytes,
                    image_type=uploaded_file.type,
                    metadata=metadata,
                )
                st.success("Analysis completed.")

    if "analysis_result" in st.session_state:
        result = st.session_state["analysis_result"]
        render_detection_verification(result=result)

    if "final_result" in st.session_state:
        result = st.session_state["final_result"]
        render_final_result(result=result)
        render_shot_image(x=round(result["position"]["statsbomb_x"],2), y=round(result["position"]["statsbomb_y"],2))

def main() -> None:
    icon = Image.open('icon.png')
    st.set_page_config(
        page_title="XG Calculator",
        page_icon=icon,
        layout="wide",
        menu_items={
            "Report a bug" : "https://github.com/sabin66/xg-prediction-thesis/issues"
        }
    )

    xg = st.Page(calculator_page, title="**XG Calculator**", default=True)
    about = st.Page("about.py", title="**About**", 
                    url_path="about", 
                    icon=":material/info:")
    github = st.Page("https://github.com/sabin66/xg-prediction-thesis", 
                     title="**GitHub**", 
                     icon=":material/code:")

    page = st.navigation(pages=[xg, about, github], 
                         position="top")
    page.run()


    


if __name__ == "__main__":
    main()
