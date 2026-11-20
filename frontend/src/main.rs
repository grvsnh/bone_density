//! Bone age assessment UI (Rust -> WebAssembly).
//!
//! The interface ships as static files on GitHub Pages. All inference happens
//! on the Rust backend; the browser handles file selection, a GPU-accelerated
//! preview (WebGPU with a Canvas2D fallback) and the multipart upload.

mod api;
mod gpu;

use std::cell::RefCell;
use std::rc::Rc;

use image::RgbaImage;
use js_sys::Uint8Array;
use wasm_bindgen::prelude::*;
use wasm_bindgen_futures::{spawn_local, JsFuture};
use web_sys::{
    DataTransfer, DragEvent, Event, File, HtmlCanvasElement, HtmlElement, HtmlInputElement,
    HtmlSelectElement, KeyboardEvent,
};

use gpu::Preview;

const MAX_PREVIEW_DIMENSION: u32 = 1600;

#[derive(Default)]
struct AppState {
    preview: Option<Preview>,
    file: Option<File>,
    endpoints: Vec<String>,
    busy: bool,
}

#[wasm_bindgen(start)]
pub fn start() {
    console_error_panic_hook::set_once();
    spawn_local(boot());
}

fn main() {
    // Trunk instantiates the module and invokes the `#[wasm_bindgen(start)]`
    // entrypoint; this exists only because the target is a binary crate.
}

async fn boot() {
    let Some(document) = web_sys::window().and_then(|window| window.document()) else {
        return;
    };
    let Some(canvas) = by_id::<HtmlCanvasElement>("preview-canvas") else {
        return;
    };

    let endpoints = api::endpoints(&document);
    let preview = Preview::new(canvas).await;
    let renderer = preview.mode();

    if let Some(tag) = by_id::<HtmlElement>("renderer-tag") {
        tag.set_text_content(Some(&format!("renderer: {renderer}")));
        let class = if renderer == "WebGPU" { "gpu" } else { "cpu" };
        let _ = tag.class_list().add_1(class);
    }
    if let Some(tag) = by_id::<HtmlElement>("renderer-used") {
        tag.set_text_content(Some(renderer));
    }

    let state = Rc::new(RefCell::new(AppState {
        preview: Some(preview),
        file: None,
        endpoints,
        busy: false,
    }));

    wire_file_input(state.clone());
    wire_drop_zone(state.clone());
    wire_controls(state.clone());
    wire_actions(state);
}

fn wire_file_input(state: Rc<RefCell<AppState>>) {
    let Some(input) = by_id::<HtmlInputElement>("file-input") else {
        return;
    };
    let input_for_closure = input.clone();
    let closure = Closure::<dyn FnMut(Event)>::new(move |_event: Event| {
        let Some(files) = input_for_closure.files() else {
            return;
        };
        if let Some(file) = files.get(0) {
            spawn_local(load_file(file, state.clone()));
        }
    });
    let _ = input.add_event_listener_with_callback("change", closure.as_ref().unchecked_ref());
    closure.forget();
}

fn wire_drop_zone(state: Rc<RefCell<AppState>>) {
    let Some(zone) = by_id::<HtmlElement>("drop-zone") else {
        return;
    };

    let pick_closure = {
        let input = by_id::<HtmlInputElement>("file-input");
        Closure::<dyn FnMut(Event)>::new(move |_event: Event| {
            if let Some(input) = &input {
                input.click();
            }
        })
    };
    let _ = zone.add_event_listener_with_callback("click", pick_closure.as_ref().unchecked_ref());
    pick_closure.forget();

    let key_closure = {
        let input = by_id::<HtmlInputElement>("file-input");
        Closure::<dyn FnMut(KeyboardEvent)>::new(move |event: KeyboardEvent| {
            if matches!(event.key().as_str(), "Enter" | " ") {
                event.prevent_default();
                if let Some(input) = &input {
                    input.click();
                }
            }
        })
    };
    let _ = zone.add_event_listener_with_callback("keydown", key_closure.as_ref().unchecked_ref());
    key_closure.forget();

    let over_closure = {
        let zone = zone.clone();
        Closure::<dyn FnMut(DragEvent)>::new(move |event: DragEvent| {
            event.prevent_default();
            let _ = zone.class_list().add_1("dragover");
        })
    };
    let _ =
        zone.add_event_listener_with_callback("dragover", over_closure.as_ref().unchecked_ref());
    over_closure.forget();

    let leave_closure = {
        let zone = zone.clone();
        Closure::<dyn FnMut(DragEvent)>::new(move |event: DragEvent| {
            event.prevent_default();
            let _ = zone.class_list().remove_1("dragover");
        })
    };
    let _ =
        zone.add_event_listener_with_callback("dragleave", leave_closure.as_ref().unchecked_ref());
    leave_closure.forget();

    let drop_closure = {
        let zone = zone.clone();
        Closure::<dyn FnMut(DragEvent)>::new(move |event: DragEvent| {
            event.prevent_default();
            let _ = zone.class_list().remove_1("dragover");
            if let Some(file) = extract_file(event.data_transfer()) {
                spawn_local(load_file(file, state.clone()));
            }
        })
    };
    let _ = zone.add_event_listener_with_callback("drop", drop_closure.as_ref().unchecked_ref());
    drop_closure.forget();
}

fn extract_file(transfer: Option<DataTransfer>) -> Option<File> {
    transfer?.files().and_then(|files| files.get(0))
}

fn wire_controls(state: Rc<RefCell<AppState>>) {
    for (id, value_id) in [
        ("brightness", "brightness-val"),
        ("contrast", "contrast-val"),
    ] {
        let Some(slider) = by_id::<HtmlInputElement>(id) else {
            continue;
        };
        let state = state.clone();
        let value_label = by_id::<HtmlElement>(value_id);
        let slider_for_closure = slider.clone();
        let closure = Closure::<dyn FnMut(Event)>::new(move |_event: Event| {
            let Ok(value) = slider_for_closure.value().parse::<f32>() else {
                return;
            };
            if let Some(label) = &value_label {
                label.set_text_content(Some(&format!("{value:.2}")));
            }

            let (brightness, contrast) = read_levels();
            if let Ok(mut state) = state.try_borrow_mut() {
                if let Some(preview) = state.preview.as_mut() {
                    preview.set_levels(brightness, contrast);
                }
            }
        });
        let _ = slider.add_event_listener_with_callback("input", closure.as_ref().unchecked_ref());
        closure.forget();
    }
}

fn wire_actions(state: Rc<RefCell<AppState>>) {
    let predict_closure = {
        let state = state.clone();
        Closure::<dyn FnMut(Event)>::new(move |_event: Event| {
            spawn_local(run_prediction(state.clone()));
        })
    };
    if let Some(button) = by_id::<HtmlElement>("predict-btn") {
        let _ = button
            .add_event_listener_with_callback("click", predict_closure.as_ref().unchecked_ref());
    }
    predict_closure.forget();

    let reset_closure = {
        let state = state.clone();
        Closure::<dyn FnMut(Event)>::new(move |_event: Event| {
            reset(&state);
        })
    };
    if let Some(button) = by_id::<HtmlElement>("reset-btn") {
        let _ = button
            .add_event_listener_with_callback("click", reset_closure.as_ref().unchecked_ref());
    }
    reset_closure.forget();
}

fn read_levels() -> (f32, f32) {
    let brightness = by_id::<HtmlInputElement>("brightness")
        .and_then(|input| input.value().parse::<f32>().ok())
        .unwrap_or(0.0);
    let contrast = by_id::<HtmlInputElement>("contrast")
        .and_then(|input| input.value().parse::<f32>().ok())
        .unwrap_or(0.0);
    (brightness, contrast)
}

async fn load_file(file: File, state: Rc<RefCell<AppState>>) {
    clear_error();
    let name = file.name();
    let name = if name.is_empty() {
        "study".to_owned()
    } else {
        name
    };
    set_file_status(&format!("Reading {name}…"));

    let buffer = match JsFuture::from(file.array_buffer()).await {
        Ok(buffer) => buffer,
        Err(error) => {
            show_error(&format!(
                "Could not read the selected file: {}",
                js_message(&error)
            ));
            return;
        }
    };
    let bytes = Uint8Array::new(&buffer).to_vec();
    if bytes.is_empty() {
        show_error("The selected file is empty.");
        return;
    }
    if bytes.len() > 32 * 1024 * 1024 {
        show_error("That image exceeds the 32 MB limit.");
        return;
    }

    let decoded = match image::load_from_memory(&bytes) {
        Ok(decoded) => decoded,
        Err(_) => {
            show_error("Unsupported or corrupt image. Use PNG, JPG/JPEG or WebP.");
            return;
        }
    };
    if decoded.width() < 32 || decoded.height() < 32 {
        show_error("The image is too small to contain a hand radiograph.");
        return;
    }

    let preview_image: RgbaImage = decoded
        .thumbnail(MAX_PREVIEW_DIMENSION, MAX_PREVIEW_DIMENSION)
        .to_rgba8();
    let (width, height) = preview_image.dimensions();

    if let Some(canvas) = by_id::<HtmlCanvasElement>("preview-canvas") {
        canvas.set_width(width);
        canvas.set_height(height);
    }

    {
        let mut state = match state.try_borrow_mut() {
            Ok(state) => state,
            Err(_) => return,
        };
        if let Some(preview) = state.preview.as_mut() {
            preview.set_image(&preview_image);
            let (brightness, contrast) = read_levels();
            preview.set_levels(brightness, contrast);
        }
        state.file = Some(file.clone());
    }

    hide_result();
    hide_bbox();
    if let Some(wrapper) = by_id::<HtmlElement>("preview-wrap") {
        let _ = wrapper.class_list().add_1("visible");
    }
    if let Some(zone) = by_id::<HtmlElement>("drop-zone") {
        let _ = zone.class_list().add_1("compact");
    }
    let renderer = state
        .try_borrow()
        .map(|state| state_renderer(&state))
        .unwrap_or("unavailable");
    set_file_status(&format!(
        "{name} · {}×{} px · preview {renderer}",
        decoded.width(),
        decoded.height()
    ));
    enable_predict(true);
}

async fn run_prediction(state: Rc<RefCell<AppState>>) {
    let (file, sex) = {
        let state = match state.try_borrow() {
            Ok(state) => state,
            Err(_) => return,
        };
        if state.busy {
            return;
        }
        let Some(file) = state.file.clone() else {
            show_error("Choose a hand radiograph first.");
            return;
        };
        (file, read_sex())
    };

    {
        let mut state = match state.try_borrow_mut() {
            Ok(state) => state,
            Err(_) => return,
        };
        state.busy = true;
    }

    clear_error();
    set_busy(true, "Assessing…");

    let endpoints = state
        .try_borrow()
        .map(|state| state.endpoints.clone())
        .unwrap_or_default();

    let outcome = api::predict(&file, &sex, &endpoints).await;

    {
        let mut state = match state.try_borrow_mut() {
            Ok(state) => state,
            Err(_) => return,
        };
        state.busy = false;
    }
    set_busy(false, "Assess bone age");

    match outcome {
        Ok(prediction) => {
            clear_error();
            show_result(&prediction);
            show_bbox(&prediction.response.hand_bbox_norm);
        }
        Err(message) => {
            hide_result();
            hide_bbox();
            show_error(&message);
        }
    }
}

fn show_result(prediction: &api::Prediction) {
    let response = &prediction.response;

    set_text("age-months", &format!("{:.1}", response.bone_age_months));
    set_text("age-years", &format!("{:.2}", response.bone_age_years));
    set_text(
        "hand-confidence",
        &format!("{:.2}%", response.hand_confidence * 100.0),
    );
    set_text("inference-ms", &format!("{:.0} ms", response.inference_ms));
    set_text(
        "bbox-coords",
        &format!(
            "{:.2}, {:.2} → {:.2}, {:.2}",
            response.hand_bbox_norm[0],
            response.hand_bbox_norm[1],
            response.hand_bbox_norm[2],
            response.hand_bbox_norm[3],
        ),
    );
    set_text("endpoint-used", &prediction.endpoint);
    set_hidden("result-empty", true);
    set_hidden("result-card", false);

    if let Some(tag) = by_id::<HtmlElement>("latency-tag") {
        tag.set_text_content(Some(&format!("{:.0} ms", response.inference_ms)));
        tag.set_hidden(false);
    }
}

fn show_bbox(bbox: &[f32; 4]) {
    let Some(element) = by_id::<HtmlElement>("bbox") else {
        return;
    };
    let left = (bbox[0] * 100.0).clamp(0.0, 100.0);
    let top = (bbox[1] * 100.0).clamp(0.0, 100.0);
    let right = (bbox[2] * 100.0).clamp(left, 100.0);
    let bottom = (bbox[3] * 100.0).clamp(top, 100.0);

    let style = element.style();
    let _ = style.set_property("left", &format!("{left:.3}%"));
    let _ = style.set_property("top", &format!("{top:.3}%"));
    let _ = style.set_property("width", &format!("{:.3}%", right - left));
    let _ = style.set_property("height", &format!("{:.3}%", bottom - top));
    let _ = element.class_list().add_1("visible");
}

fn hide_bbox() {
    if let Some(element) = by_id::<HtmlElement>("bbox") {
        let _ = element.class_list().remove_1("visible");
    }
}

fn hide_result() {
    set_hidden("result-card", true);
    set_hidden("result-empty", false);
    if let Some(tag) = by_id::<HtmlElement>("latency-tag") {
        tag.set_hidden(true);
    }
}

fn reset(state: &Rc<RefCell<AppState>>) {
    if let Ok(mut state) = state.try_borrow_mut() {
        state.file = None;
        state.busy = false;
    }
    if let Some(input) = by_id::<HtmlInputElement>("file-input") {
        input.set_value("");
    }
    hide_result();
    hide_bbox();
    clear_error();
    set_file_status("No study loaded.");
    set_busy(false, "Assess bone age");
    enable_predict(false);
    if let Some(wrapper) = by_id::<HtmlElement>("preview-wrap") {
        let _ = wrapper.class_list().remove_1("visible");
    }
    if let Some(zone) = by_id::<HtmlElement>("drop-zone") {
        let _ = zone.class_list().remove_1("compact");
    }
}

fn set_busy(busy: bool, label: &str) {
    for id in ["predict-btn", "reset-btn"] {
        if let Some(button) = by_id::<HtmlElement>(id) {
            if id == "predict-btn" {
                button.set_text_content(Some(label));
            }
            let _ = if busy {
                button.set_attribute("disabled", "")
            } else {
                button.remove_attribute("disabled")
            };
        }
    }
}

fn enable_predict(enabled: bool) {
    if let Some(button) = by_id::<HtmlElement>("predict-btn") {
        let _ = if enabled {
            button.remove_attribute("disabled")
        } else {
            button.set_attribute("disabled", "")
        };
    }
    if let Some(reset_button) = by_id::<HtmlElement>("reset-btn") {
        let _ = if enabled {
            reset_button.remove_attribute("disabled")
        } else {
            reset_button.set_attribute("disabled", "")
        };
    }
}

fn set_file_status(message: &str) {
    if let Some(element) = by_id::<HtmlElement>("file-name") {
        element.set_text_content(Some(message));
    }
}

fn state_renderer(state: &AppState) -> &'static str {
    state
        .preview
        .as_ref()
        .map(Preview::mode)
        .unwrap_or("unavailable")
}

fn read_sex() -> String {
    by_id::<HtmlSelectElement>("sex")
        .map(|select| select.value())
        .unwrap_or_else(|| "male".to_owned())
}

fn show_error(message: &str) {
    if let Some(element) = by_id::<HtmlElement>("error") {
        element.set_text_content(Some(message));
        let _ = element.class_list().add_1("visible");
    }
}

fn clear_error() {
    if let Some(element) = by_id::<HtmlElement>("error") {
        element.set_text_content(Some(""));
        let _ = element.class_list().remove_1("visible");
    }
}

fn set_text(id: &str, value: &str) {
    if let Some(element) = by_id::<HtmlElement>(id) {
        element.set_text_content(Some(value));
    }
}

fn set_hidden(id: &str, hidden: bool) {
    if let Some(element) = by_id::<HtmlElement>(id) {
        element.set_hidden(hidden);
    }
}

fn by_id<T: JsCast>(id: &str) -> Option<T> {
    web_sys::window()?
        .document()?
        .get_element_by_id(id)
        .and_then(|element| element.dyn_into::<T>().ok())
}

fn js_message(value: &JsValue) -> String {
    value
        .as_string()
        .or_else(|| {
            value
                .dyn_ref::<js_sys::Error>()
                .map(|error| String::from(error.message()))
        })
        .unwrap_or_else(|| "unknown browser error".to_owned())
}
