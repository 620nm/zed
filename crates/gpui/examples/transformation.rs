#![cfg_attr(target_family = "wasm", no_main)]

//! Rotates and scales whole elements with [`Styled::transform`]: a card with a border,
//! a shadow, an image, an SVG and underlined text, a row of tilted buttons that grow
//! while hovered, and a turning card clipped by its parent. Hover the buttons near
//! their corners to see that they take mouse input where they are drawn.

#[path = "example_support/fonts.rs"]
mod example_support;

use std::{path::PathBuf, time::Duration};

use gpui::{
    Animation, AnimationExt as _, App, Bounds, BoxShadow, Context, Transformation, Window,
    WindowBounds, WindowOptions, div, hsla, img, percentage, point, prelude::*, px, radians, rgb,
    size, svg,
};
use gpui_platform::application;

const APP_ICON_PNG: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/examples/image/app-icon.png");
const ARROW_CIRCLE_SVG: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/examples/image/arrow_circle.svg"
);

struct TransformationExample;

fn card() -> gpui::Div {
    div()
        .flex()
        .flex_col()
        .gap_2()
        .items_center()
        .p_4()
        .w(px(180.))
        .rounded(px(12.))
        .border_2()
        .border_color(rgb(0x1e3a8a))
        .bg(rgb(0xdbeafe))
        .shadow(vec![
            BoxShadow::new(px(4.), px(6.), hsla(0., 0., 0., 0.3)).blur_radius(px(8.)),
        ])
        .child(img(PathBuf::from(APP_ICON_PNG)).size_12().rounded(px(8.)))
        .child(
            svg()
                .external_path(ARROW_CIRCLE_SVG)
                .size_6()
                .text_color(rgb(0x1e3a8a)),
        )
        .child(
            div()
                .text_color(rgb(0x111827))
                .underline()
                .child("Transformed card"),
        )
}

fn button(index: usize) -> impl IntoElement {
    div()
        .id(("button", index))
        .px_4()
        .py_2()
        .rounded(px(6.))
        .bg(rgb(0x16a34a))
        .text_color(gpui::white())
        .cursor_pointer()
        .transform(Transformation::rotate(radians(-0.2 + 0.1 * index as f32)))
        .hover(|style| {
            style.bg(rgb(0x15803d)).transform(
                Transformation::rotate(radians(-0.2 + 0.1 * index as f32))
                    .with_scaling(size(1.2, 1.2)),
            )
        })
        .child(format!("Button {}", index + 1))
}

impl Render for TransformationExample {
    fn render(&mut self, _window: &mut Window, _cx: &mut Context<Self>) -> impl IntoElement {
        div()
            .flex()
            .flex_col()
            .gap_12()
            .p_12()
            .size_full()
            .bg(rgb(0xf3f4f6))
            .child(
                div()
                    .flex()
                    .gap_16()
                    .items_center()
                    .child(card().transform(Transformation::rotate(radians(0.15))))
                    .child(
                        card().transform(
                            Transformation::scale(size(0.8, 1.1))
                                .with_translation(point(px(0.), px(10.))),
                        ),
                    )
                    .child(
                        div()
                            .size(px(220.))
                            .rounded(px(12.))
                            .overflow_hidden()
                            .bg(rgb(0xe5e7eb))
                            .flex()
                            .items_center()
                            .justify_center()
                            .child(card().with_animation(
                                "turning card",
                                Animation::new(Duration::from_secs(8)).repeat(),
                                |card, delta| {
                                    card.transform(Transformation::rotate(percentage(delta)))
                                },
                            )),
                    ),
            )
            .child(div().flex().gap_8().children((0..4).map(button)))
    }
}

fn run_example() {
    application().run(|cx: &mut App| {
        if !example_support::load_fonts(cx) {
            return;
        }
        let options = WindowOptions {
            window_bounds: Some(WindowBounds::Windowed(Bounds::centered(
                None,
                size(px(860.), px(520.)),
                cx,
            ))),
            ..Default::default()
        };
        cx.open_window(options, |_, cx| {
            cx.activate(false);
            cx.new(|_| TransformationExample)
        })
        .expect("failed to open window");
    });
}

#[cfg(not(target_family = "wasm"))]
fn main() {
    run_example();
}

#[cfg(target_family = "wasm")]
#[wasm_bindgen::prelude::wasm_bindgen(start)]
pub fn start() {
    gpui_platform::web_init();
    run_example();
}
