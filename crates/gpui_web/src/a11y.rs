//! Exposes GPUI's accessibility tree to assistive technology in the browser.
//!
//! Nothing GPUI draws into its canvas is visible to assistive technology, and
//! browsers offer no API for handing them an accessibility tree. Instead, this
//! module plays the part of the native AccessKit adapters by keeping a
//! visually hidden DOM subtree in sync with GPUI's tree (see
//! [`crate::a11y_tree`]), from which the browser builds its own accessibility
//! tree. Each element is laid over its node's bounds, so that screen reader
//! highlights and touch exploration line up with the canvas.
//!
//! Keyboard input only reaches GPUI through the IME mirror, so focus has to
//! stay there. GPUI's focused node is exposed as the mirror's
//! `aria-activedescendant` instead, and when assistive technology moves focus
//! onto an element, focus is requested for its node and handed back to the
//! mirror.
//!
//! Browsers deliberately don't reveal whether assistive technology is running,
//! so nothing is mirrored, and GPUI doesn't build its tree, until the user
//! presses a visually hidden "Enable accessibility" button at the start of the
//! page. Pressing it stands in for the activation signal native platforms
//! provide, and accessibility then stays active for the lifetime of the
//! window.

use std::cell::{Cell, RefCell};
use std::rc::{Rc, Weak};

use accesskit::{Action, ActionRequest, NodeId, TreeId, TreeUpdate};
use anyhow::Context as _;
use gpui::{A11yCallbacks, Bounds, Pixels};
use wasm_bindgen::{JsCast, JsValue};

use crate::a11y_tree::{A11yTree, MirrorDom, action_for_key, node_id_for_element_id};
use crate::events::EventListenerHandle;
use crate::window::WebWindowInner;

pub(crate) struct WebA11y {
    container: web_sys::HtmlElement,
    activation_button: web_sys::HtmlElement,
    callbacks: A11yCallbacks,
    is_active: Cell<bool>,
    tree: RefCell<A11yTree<WebMirrorDom>>,
    /// The canvas bounds the container was last laid over, in CSS pixels.
    container_bounds: Cell<Option<[f64; 4]>>,
    _listeners: Vec<EventListenerHandle>,
}

impl WebA11y {
    pub(crate) fn new(
        window: &Rc<WebWindowInner>,
        callbacks: A11yCallbacks,
    ) -> anyhow::Result<Rc<Self>> {
        let document = window
            .browser_window
            .document()
            .context("No `document` found on window")?;
        let body = document.body().context("No `body` found on document")?;

        let container = create_element(&document, "div")?;
        set_style(
            &container,
            &[
                ("position", "fixed"),
                ("left", "0"),
                ("top", "0"),
                ("width", "0"),
                ("height", "0"),
                // Makes the container the containing block of the elements
                // inside, which are all `position: fixed`. Each element is
                // then positioned relative to the canvas, however deeply it
                // is nested.
                ("contain", "layout"),
                ("overflow", "hidden"),
                ("opacity", "0"),
                ("pointer-events", "none"),
            ],
        )?;

        let activation_button = create_element(&document, "button")?;
        activation_button
            .set_attribute("type", "button")
            .map_err(|error| anyhow::anyhow!("Failed to set button type: {error:?}"))?;
        activation_button.set_text_content(Some("Enable accessibility"));
        set_style(
            &activation_button,
            &[
                ("position", "fixed"),
                ("left", "0"),
                ("top", "0"),
                ("width", "1px"),
                ("height", "1px"),
                ("margin", "0"),
                ("padding", "0"),
                ("border", "0"),
                ("overflow", "hidden"),
            ],
        )?;
        container
            .append_child(&activation_button)
            .map_err(|error| anyhow::anyhow!("Failed to append activation button: {error:?}"))?;
        // Ahead of everything else on the page, so that the activation button
        // is the first thing a screen reader reads.
        body.prepend_with_node_1(&container).map_err(|error| {
            anyhow::anyhow!("Failed to insert accessibility container: {error:?}")
        })?;

        let dom = WebMirrorDom {
            document,
            container: container.clone(),
        };
        Ok(Rc::new_cyclic(|this: &Weak<Self>| {
            let target: &web_sys::EventTarget = container.as_ref();
            let listen =
                |event_name: &'static str, handler: fn(&Self, &Rc<WebWindowInner>, JsValue)| {
                    let this = this.clone();
                    let window = Rc::downgrade(window);
                    EventListenerHandle::add(target, event_name, move |event: JsValue| {
                        if let (Some(this), Some(window)) = (this.upgrade(), window.upgrade()) {
                            handler(&this, &window, event);
                        }
                    })
                };
            let listeners = vec![
                listen("click", Self::handle_click),
                listen("focusin", Self::handle_focus_in),
                listen("keydown", Self::handle_key_down),
            ];
            Self {
                container: container.clone(),
                activation_button,
                callbacks,
                is_active: Cell::new(false),
                tree: RefCell::new(A11yTree::new(dom)),
                container_bounds: Cell::new(None),
                _listeners: listeners,
            }
        }))
    }

    pub(crate) fn update(&self, tree_update: TreeUpdate, window: &WebWindowInner) {
        if !self.is_active.get() {
            return;
        }
        let canvas_bounds = window.canvas.get_bounding_client_rect();
        self.lay_over(&canvas_bounds);
        let scale_factor = {
            let state = window.state.borrow();
            let logical_width = f64::from(f32::from(state.bounds.size.width));
            // GPUI's logical pixels are CSS pixels, unless the canvas had to
            // be made smaller than its CSS size at the device pixel ratio,
            // e.g. to fit the GPU's maximum texture size. The browser then
            // stretches it over the canvas, and the elements must follow.
            if logical_width > 0. && canvas_bounds.width() > 0. {
                state.scale_factor * (logical_width / canvas_bounds.width()) as f32
            } else {
                state.scale_factor
            }
        };
        let mut tree = self.tree.borrow_mut();
        tree.update(tree_update, scale_factor);
        window
            .ime_mirror
            .set_active_descendant(tree.focused_element_id().as_deref());
    }

    fn activate(&self, window: &Rc<WebWindowInner>) {
        if self.is_active.replace(true) {
            return;
        }
        let document = window.browser_window.document();
        let element: &web_sys::Element = self.activation_button.as_ref();
        let button_had_focus = document
            .and_then(|document| document.active_element())
            .is_some_and(|active| &active == element);
        element.remove();
        if let Some(tree_update) = (self.callbacks.activation)() {
            self.update(tree_update, window);
        }
        if button_had_focus {
            window.focus_ime_mirror();
        }
    }

    fn request_action(&self, action: Action, target_node: NodeId) {
        (self.callbacks.action)(ActionRequest {
            action,
            target_tree: TreeId::ROOT,
            target_node,
            data: None,
        });
    }

    fn handle_click(&self, window: &Rc<WebWindowInner>, event: JsValue) {
        let event: web_sys::Event = event.unchecked_into();
        let Some(target) = event_target_element(&event) else {
            return;
        };
        if !self.is_active.get() {
            let button: &web_sys::Node = self.activation_button.as_ref();
            if button.contains(Some(target.as_ref())) {
                self.activate(window);
            }
            return;
        }
        if let Some(node_id) = mirrored_node_id(&target) {
            self.request_action(Action::Click, node_id);
        }
    }

    /// Assistive technology moved focus onto an element. Keyboard input must
    /// keep reaching GPUI, so this only requests focus for the node and puts
    /// focus back on the IME mirror, pointing it at the element right away.
    fn handle_focus_in(&self, window: &Rc<WebWindowInner>, event: JsValue) {
        let event: web_sys::FocusEvent = event.unchecked_into();
        let Some(target) = event_target_element(&event) else {
            return;
        };
        let Some(node_id) = mirrored_node_id(&target) else {
            return;
        };
        self.request_action(Action::Focus, node_id);
        // Focus only goes back where it came from: while the mirror is blurred
        // on purpose, e.g. to dismiss a software keyboard, it stays blurred.
        let came_from_ime_mirror = event
            .related_target()
            .is_some_and(|related_target| &related_target == window.ime_mirror.event_target());
        if came_from_ime_mirror {
            window.ime_mirror.set_active_descendant(Some(&target.id()));
            window.focus_ime_mirror();
        }
    }

    /// Browsers adjust ARIA range widgets on behalf of assistive technology
    /// by dispatching arrow key presses at them.
    fn handle_key_down(&self, _window: &Rc<WebWindowInner>, event: JsValue) {
        let event: web_sys::KeyboardEvent = event.unchecked_into();
        let Some(node_id) =
            event_target_element(&event).and_then(|target| mirrored_node_id(&target))
        else {
            return;
        };
        let action = self
            .tree
            .borrow()
            .node(node_id)
            .and_then(|node| action_for_key(node, &event.key()));
        if let Some(action) = action {
            event.prevent_default();
            self.request_action(action, node_id);
        }
    }

    /// Lays the container over the canvas, so that element bounds can be
    /// given relative to the window, as GPUI reports them.
    fn lay_over(&self, canvas_bounds: &web_sys::DomRect) {
        let bounds = [
            canvas_bounds.left(),
            canvas_bounds.top(),
            canvas_bounds.width(),
            canvas_bounds.height(),
        ];
        if self.container_bounds.replace(Some(bounds)) == Some(bounds) {
            return;
        }
        let [left, top, width, height] = bounds.map(|value| format!("{value}px"));
        if let Err(error) = set_style(
            &self.container,
            &[
                ("left", &left),
                ("top", &top),
                ("width", &width),
                ("height", &height),
            ],
        ) {
            log::warn!("Failed to position the accessibility tree: {error:#}");
        }
    }
}

impl Drop for WebA11y {
    fn drop(&mut self) {
        let container: &web_sys::Element = self.container.as_ref();
        container.remove();
    }
}

struct WebMirrorDom {
    document: web_sys::Document,
    container: web_sys::HtmlElement,
}

impl MirrorDom for WebMirrorDom {
    type Element = web_sys::HtmlElement;

    fn create_element(&mut self, id: &str) -> anyhow::Result<Self::Element> {
        let element = create_element(&self.document, "div")?;
        element.set_id(id);
        set_style(
            &element,
            &[
                ("position", "fixed"),
                ("box-sizing", "border-box"),
                ("margin", "0"),
                ("padding", "0"),
                ("border", "0"),
                ("overflow", "hidden"),
            ],
        )?;
        self.set_bounds(&element, None);
        Ok(element)
    }

    fn set_attribute(&mut self, element: &Self::Element, name: &str, value: &str) {
        if let Err(error) = element.set_attribute(name, value) {
            log::warn!("Failed to set accessibility attribute {name}: {error:?}");
        }
    }

    fn remove_attribute(&mut self, element: &Self::Element, name: &str) {
        if let Err(error) = element.remove_attribute(name) {
            log::warn!("Failed to remove accessibility attribute {name}: {error:?}");
        }
    }

    fn set_text(&mut self, element: &Self::Element, text: Option<&str>) {
        let first_child = element.first_child();
        let text_node = first_child
            .clone()
            .filter(|child| child.node_type() == web_sys::Node::TEXT_NODE);
        let result = match (text_node, text) {
            (Some(text_node), Some(text)) => {
                text_node.set_node_value(Some(text));
                Ok(())
            }
            (Some(text_node), None) => element.remove_child(&text_node).map(drop),
            (None, Some(text)) => element
                .insert_before(&self.document.create_text_node(text), first_child.as_ref())
                .map(drop),
            (None, None) => Ok(()),
        };
        if let Err(error) = result {
            log::warn!("Failed to set accessibility text: {error:?}");
        }
    }

    fn set_bounds(&mut self, element: &Self::Element, bounds: Option<Bounds<Pixels>>) {
        let [left, top, width, height] = match bounds {
            Some(bounds) => [
                bounds.origin.x,
                bounds.origin.y,
                bounds.size.width,
                bounds.size.height,
            ]
            .map(|value| format!("{}px", f32::from(value))),
            None => ["0", "0", "100%", "100%"].map(str::to_string),
        };
        if let Err(error) = set_style(
            element,
            &[
                ("left", &left),
                ("top", &top),
                ("width", &width),
                ("height", &height),
            ],
        ) {
            log::warn!("Failed to position accessibility element: {error:#}");
        }
    }

    fn first_child(&self, parent: &Self::Element) -> Option<Self::Element> {
        parent.first_element_child()?.dyn_into().ok()
    }

    fn next_sibling(&self, element: &Self::Element) -> Option<Self::Element> {
        element.next_element_sibling()?.dyn_into().ok()
    }

    fn insert_before(
        &mut self,
        parent: &Self::Element,
        child: &Self::Element,
        reference: Option<&Self::Element>,
    ) {
        let reference: Option<&web_sys::Node> = reference.map(|reference| reference.as_ref());
        if let Err(error) = parent.insert_before(child, reference) {
            log::warn!("Failed to move accessibility element: {error:?}");
        }
    }

    fn remove(&mut self, element: &Self::Element) {
        let element: &web_sys::Element = element.as_ref();
        element.remove();
    }

    fn set_root(&mut self, root: &Self::Element) {
        self.container.replace_children_with_node_1(root);
    }
}

fn create_element(document: &web_sys::Document, tag: &str) -> anyhow::Result<web_sys::HtmlElement> {
    document
        .create_element(tag)
        .map_err(|error| anyhow::anyhow!("Failed to create {tag} element: {error:?}"))?
        .dyn_into()
        .map_err(|error| anyhow::anyhow!("Created {tag} element is not an HTML element: {error:?}"))
}

/// A CSP that blocks inline styles still allows per-property CSSOM writes.
fn set_style(element: &web_sys::HtmlElement, properties: &[(&str, &str)]) -> anyhow::Result<()> {
    let style = element.style();
    for (property, value) in properties {
        style
            .set_property(property, value)
            .map_err(|error| anyhow::anyhow!("Failed to set {property} style: {error:?}"))?;
    }
    Ok(())
}

fn event_target_element(event: &web_sys::Event) -> Option<web_sys::Element> {
    event.target()?.dyn_into().ok()
}

fn mirrored_node_id(element: &web_sys::Element) -> Option<NodeId> {
    let mut element = Some(element.clone());
    while let Some(current) = element {
        if let Some(node_id) = node_id_for_element_id(&current.id()) {
            return Some(node_id);
        }
        element = current.parent_element();
    }
    None
}
