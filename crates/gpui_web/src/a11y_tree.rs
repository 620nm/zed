//! Mirrors an AccessKit tree into ARIA-annotated DOM elements.
//!
//! This is the browser-independent half of [`crate::a11y`]: it decides what
//! each element should look like and which DOM operations bring the previous
//! state up to date, through [`MirrorDom`], so that it can be tested without
//! a browser.

use accesskit::{Action, Node, NodeId, Role, Toggled, TreeUpdate};
use gpui::{Bounds, Pixels, point, px, size};
use std::collections::{HashMap, HashSet};

const ELEMENT_ID_PREFIX: &str = "gpui-a11y-";

/// The DOM id of the element that mirrors `node_id`.
pub(crate) fn element_id(node_id: NodeId) -> String {
    format!("{ELEMENT_ID_PREFIX}{}", node_id.0)
}

/// The node mirrored by the element with the given DOM id, if any.
pub(crate) fn node_id_for_element_id(element_id: &str) -> Option<NodeId> {
    element_id
        .strip_prefix(ELEMENT_ID_PREFIX)?
        .parse()
        .ok()
        .map(NodeId)
}

/// The DOM operations the mirror is built from.
pub(crate) trait MirrorDom {
    type Element: Clone + PartialEq;

    /// Creates a detached element with the given DOM id that fills the
    /// container, as if `set_bounds(element, None)` had been called.
    fn create_element(&mut self, id: &str) -> anyhow::Result<Self::Element>;
    fn set_attribute(&mut self, element: &Self::Element, name: &str, value: &str);
    fn remove_attribute(&mut self, element: &Self::Element, name: &str);
    /// Sets the text the element holds ahead of its child elements.
    fn set_text(&mut self, element: &Self::Element, text: Option<&str>);
    /// Positions the element over `bounds` in the container, which are in
    /// CSS pixels, or makes it fill the container.
    fn set_bounds(&mut self, element: &Self::Element, bounds: Option<Bounds<Pixels>>);
    fn first_child(&self, parent: &Self::Element) -> Option<Self::Element>;
    fn next_sibling(&self, element: &Self::Element) -> Option<Self::Element>;
    /// Moves `child` into `parent` before `reference`, or at the end.
    fn insert_before(
        &mut self,
        parent: &Self::Element,
        child: &Self::Element,
        reference: Option<&Self::Element>,
    );
    fn remove(&mut self, element: &Self::Element);
    /// Makes `root` the only element in the container.
    fn set_root(&mut self, root: &Self::Element);
}

/// The DOM state that mirrors one AccessKit node.
#[derive(Debug, Default, PartialEq)]
struct ElementDescription {
    attributes: Vec<(&'static str, String)>,
    text: Option<String>,
    bounds: Option<Bounds<Pixels>>,
}

/// The ARIA role that conveys an AccessKit role, or `None` for a generic
/// element.
fn aria_role(role: Role) -> Option<&'static str> {
    Some(match role {
        Role::Alert => "alert",
        Role::AlertDialog => "alertdialog",
        Role::Application => "application",
        Role::Article => "article",
        Role::Banner | Role::Header => "banner",
        Role::Blockquote => "blockquote",
        Role::Button | Role::DefaultButton => "button",
        Role::Caption => "caption",
        Role::Cell => "cell",
        Role::CheckBox => "checkbox",
        Role::Code => "code",
        Role::ColumnHeader => "columnheader",
        Role::ComboBox | Role::EditableComboBox => "combobox",
        Role::Comment => "comment",
        Role::Complementary => "complementary",
        Role::ContentDeletion => "deletion",
        Role::ContentInfo | Role::Footer => "contentinfo",
        Role::ContentInsertion => "insertion",
        Role::Definition => "definition",
        Role::Dialog => "dialog",
        Role::Document => "document",
        Role::Emphasis => "emphasis",
        Role::Feed => "feed",
        Role::Figure => "figure",
        Role::Form => "form",
        Role::GraphicsDocument => "graphics-document",
        Role::GraphicsObject => "graphics-object",
        Role::GraphicsSymbol => "graphics-symbol",
        Role::Grid | Role::ListGrid => "grid",
        Role::GridCell => "gridcell",
        Role::Group => "group",
        Role::Heading => "heading",
        Role::Image => "img",
        Role::Link => "link",
        Role::List => "list",
        Role::ListBox | Role::MenuListPopup => "listbox",
        Role::ListBoxOption | Role::MenuListOption => "option",
        Role::ListItem => "listitem",
        Role::Log => "log",
        Role::Main => "main",
        Role::Mark => "mark",
        Role::Marquee => "marquee",
        Role::Math => "math",
        Role::Menu => "menu",
        Role::MenuBar => "menubar",
        Role::MenuItem => "menuitem",
        Role::MenuItemCheckBox => "menuitemcheckbox",
        Role::MenuItemRadio => "menuitemradio",
        Role::Meter => "meter",
        Role::Navigation => "navigation",
        Role::Note => "note",
        Role::Paragraph => "paragraph",
        Role::ProgressIndicator => "progressbar",
        Role::RadioButton => "radio",
        Role::RadioGroup => "radiogroup",
        Role::Region => "region",
        Role::Row => "row",
        Role::RowGroup => "rowgroup",
        Role::RowHeader => "rowheader",
        Role::ScrollBar => "scrollbar",
        Role::Search => "search",
        Role::SearchInput => "searchbox",
        Role::Slider => "slider",
        Role::NumberInput | Role::SpinButton => "spinbutton",
        Role::Splitter => "separator",
        Role::Status => "status",
        Role::Strong => "strong",
        Role::Suggestion => "suggestion",
        Role::Switch => "switch",
        Role::Tab => "tab",
        Role::Table => "table",
        Role::TabList => "tablist",
        Role::TabPanel => "tabpanel",
        Role::Term => "term",
        Role::DateInput
        | Role::DateTimeInput
        | Role::EmailInput
        | Role::MonthInput
        | Role::MultilineTextInput
        | Role::PasswordInput
        | Role::PhoneNumberInput
        | Role::TextInput
        | Role::TimeInput
        | Role::UrlInput
        | Role::WeekInput => "textbox",
        Role::Time => "time",
        Role::Timer => "timer",
        Role::Toolbar => "toolbar",
        Role::Tooltip => "tooltip",
        Role::Tree => "tree",
        Role::TreeGrid => "treegrid",
        Role::TreeItem => "treeitem",
        _ => return None,
    })
}

/// Whether the node's value is its visible text, which the element holds as
/// content so that browsers derive names and text field values from it as
/// they would for real markup.
fn value_is_content(role: Role) -> bool {
    matches!(
        role,
        Role::Label
            | Role::TextRun
            | Role::ComboBox
            | Role::EditableComboBox
            | Role::DateInput
            | Role::DateTimeInput
            | Role::EmailInput
            | Role::MonthInput
            | Role::MultilineTextInput
            | Role::PhoneNumberInput
            | Role::SearchInput
            | Role::TextInput
            | Role::TimeInput
            | Role::UrlInput
            | Role::WeekInput
    )
}

/// Whether the node is a range widget, whose value ARIA conveys through
/// `aria-valuenow` and `aria-valuetext`.
fn is_range(role: Role) -> bool {
    matches!(
        role,
        Role::Meter
            | Role::NumberInput
            | Role::ProgressIndicator
            | Role::ScrollBar
            | Role::Slider
            | Role::SpinButton
            | Role::Splitter
    )
}

#[derive(Default)]
struct Attributes(Vec<(&'static str, String)>);

impl Attributes {
    fn push(&mut self, name: &'static str, value: Option<impl ToString>) {
        if let Some(value) = value {
            self.0.push((name, value.to_string()));
        }
    }
}

fn describe(node: &Node, scale_factor: f32) -> ElementDescription {
    fn element_ids(node_ids: &[NodeId]) -> Option<String> {
        (!node_ids.is_empty()).then(|| {
            node_ids
                .iter()
                .map(|node_id| element_id(*node_id))
                .collect::<Vec<_>>()
                .join(" ")
        })
    }

    let role = node.role();
    let mut attributes = Attributes::default();

    attributes.push("role", aria_role(role));
    attributes.push("aria-label", node.label());
    attributes.push("aria-description", node.description());
    attributes.push("aria-placeholder", node.placeholder());
    attributes.push("aria-roledescription", node.role_description());
    attributes.push("aria-keyshortcuts", node.keyboard_shortcut());
    attributes.push("lang", node.language());

    if is_range(role) {
        attributes.push("aria-valuetext", node.value());
        attributes.push("aria-valuenow", node.numeric_value());
        attributes.push("aria-valuemin", node.min_numeric_value());
        attributes.push("aria-valuemax", node.max_numeric_value());
    }

    let flag = |set: bool| set.then_some("true");
    attributes.push("aria-disabled", flag(node.is_disabled()));
    attributes.push("aria-hidden", flag(node.is_hidden()));
    attributes.push("aria-readonly", flag(node.is_read_only()));
    attributes.push("aria-required", flag(node.is_required()));
    attributes.push("aria-modal", flag(node.is_modal()));
    attributes.push("aria-busy", flag(node.is_busy()));
    attributes.push("aria-multiselectable", flag(node.is_multiselectable()));
    attributes.push("aria-multiline", flag(role == Role::MultilineTextInput));
    attributes.push("aria-expanded", node.is_expanded());
    attributes.push("aria-selected", node.is_selected());

    let toggled = node.toggled().map(|toggled| match toggled {
        Toggled::True => "true",
        Toggled::False => "false",
        Toggled::Mixed => "mixed",
    });
    if matches!(role, Role::Button | Role::DefaultButton) {
        attributes.push("aria-pressed", toggled);
    } else {
        attributes.push("aria-checked", toggled);
    }

    attributes.push(
        "aria-orientation",
        node.orientation().map(|orientation| match orientation {
            accesskit::Orientation::Horizontal => "horizontal",
            accesskit::Orientation::Vertical => "vertical",
        }),
    );
    attributes.push("aria-level", node.level());
    // AccessKit positions and indices count from zero, ARIA's from one.
    attributes.push(
        "aria-posinset",
        node.position_in_set().map(|position| position + 1),
    );
    attributes.push("aria-setsize", node.size_of_set());
    attributes.push("aria-rowindex", node.row_index().map(|index| index + 1));
    attributes.push("aria-colindex", node.column_index().map(|index| index + 1));
    attributes.push("aria-rowcount", node.row_count());
    attributes.push("aria-colcount", node.column_count());
    attributes.push("aria-rowspan", node.row_span());
    attributes.push("aria-colspan", node.column_span());

    attributes.push(
        "aria-live",
        node.live().map(|live| match live {
            accesskit::Live::Off => "off",
            accesskit::Live::Polite => "polite",
            accesskit::Live::Assertive => "assertive",
        }),
    );
    attributes.push("aria-atomic", flag(node.is_live_atomic()));
    attributes.push(
        "aria-current",
        node.aria_current().map(|current| match current {
            accesskit::AriaCurrent::False => "false",
            accesskit::AriaCurrent::True => "true",
            accesskit::AriaCurrent::Page => "page",
            accesskit::AriaCurrent::Step => "step",
            accesskit::AriaCurrent::Location => "location",
            accesskit::AriaCurrent::Date => "date",
            accesskit::AriaCurrent::Time => "time",
        }),
    );
    attributes.push(
        "aria-haspopup",
        node.has_popup().map(|popup| match popup {
            accesskit::HasPopup::Menu => "menu",
            accesskit::HasPopup::Listbox => "listbox",
            accesskit::HasPopup::Tree => "tree",
            accesskit::HasPopup::Grid => "grid",
            accesskit::HasPopup::Dialog => "dialog",
        }),
    );
    attributes.push(
        "aria-invalid",
        node.invalid().map(|invalid| match invalid {
            accesskit::Invalid::True => "true",
            accesskit::Invalid::Grammar => "grammar",
            accesskit::Invalid::Spelling => "spelling",
        }),
    );
    attributes.push(
        "aria-autocomplete",
        node.auto_complete()
            .map(|auto_complete| match auto_complete {
                accesskit::AutoComplete::Inline => "inline",
                accesskit::AutoComplete::List => "list",
                accesskit::AutoComplete::Both => "both",
            }),
    );
    attributes.push(
        "aria-sort",
        node.sort_direction().map(|direction| match direction {
            accesskit::SortDirection::Ascending => "ascending",
            accesskit::SortDirection::Descending => "descending",
            accesskit::SortDirection::Other => "other",
        }),
    );

    attributes.push("aria-labelledby", element_ids(node.labelled_by()));
    attributes.push("aria-describedby", element_ids(node.described_by()));
    attributes.push("aria-controls", element_ids(node.controls()));
    attributes.push("aria-owns", element_ids(node.owns()));
    attributes.push("aria-flowto", element_ids(node.flow_to()));
    attributes.push("aria-details", element_ids(node.details()));
    attributes.push(
        "aria-activedescendant",
        node.active_descendant().map(element_id),
    );
    attributes.push("aria-errormessage", node.error_message().map(element_id));

    // Lets assistive technology move focus here. The element hands focus on
    // to the IME mirror right away, see `crate::a11y`.
    attributes.push(
        "tabindex",
        node.supports_action(Action::Focus).then_some("-1"),
    );

    // GPUI never sets `transform`, so bounds are relative to the window, in
    // physical pixels.
    let scale_factor = f64::from(scale_factor);
    let bounds = node.bounds().map(|rect| {
        Bounds::new(
            point(
                px((rect.x0 / scale_factor) as f32),
                px((rect.y0 / scale_factor) as f32),
            ),
            size(
                px((rect.width() / scale_factor) as f32),
                px((rect.height() / scale_factor) as f32),
            ),
        )
    });

    ElementDescription {
        attributes: attributes.0,
        text: node
            .value()
            .filter(|_| value_is_content(role))
            .map(str::to_string),
        bounds,
    }
}

/// The action that a key press, synthesized by assistive technology to
/// adjust a range widget, stands for.
pub(crate) fn action_for_key(node: &Node, key: &str) -> Option<Action> {
    let action = match key {
        "ArrowUp" | "ArrowRight" => Action::Increment,
        "ArrowDown" | "ArrowLeft" => Action::Decrement,
        _ => return None,
    };
    node.supports_action(action).then_some(action)
}

struct MirroredNode<Element> {
    element: Element,
    node: Node,
    description: ElementDescription,
}

/// The mirrored tree, updated in place by node id.
pub(crate) struct A11yTree<Dom: MirrorDom> {
    dom: Dom,
    root: Option<NodeId>,
    focus: Option<NodeId>,
    scale_factor: f32,
    nodes: HashMap<NodeId, MirroredNode<Dom::Element>>,
}

impl<Dom: MirrorDom> A11yTree<Dom> {
    pub(crate) fn new(dom: Dom) -> Self {
        Self {
            dom,
            root: None,
            focus: None,
            scale_factor: 0.,
            nodes: HashMap::default(),
        }
    }

    pub(crate) fn node(&self, node_id: NodeId) -> Option<&Node> {
        Some(&self.nodes.get(&node_id)?.node)
    }

    /// The DOM id of the element mirroring the focused node, unless the
    /// window itself has focus.
    pub(crate) fn focused_element_id(&self) -> Option<String> {
        let focus = self.focus?;
        (self.root != Some(focus) && self.nodes.contains_key(&focus)).then(|| element_id(focus))
    }

    /// Applies `update` to the DOM. `scale_factor` is the number of physical
    /// pixels, which node bounds are given in, per CSS pixel.
    ///
    /// GPUI sends every node on every frame. Only what differs from the
    /// previous state is written, since every DOM change can make the
    /// browser notify assistive technology.
    pub(crate) fn update(&mut self, update: TreeUpdate, scale_factor: f32) {
        if self.scale_factor != scale_factor {
            self.scale_factor = scale_factor;
            for mirrored in self.nodes.values_mut() {
                let description = describe(&mirrored.node, scale_factor);
                apply_description(
                    &mut self.dom,
                    &mirrored.element,
                    &mirrored.description,
                    &description,
                );
                mirrored.description = description;
            }
        }

        let new_root = update
            .tree
            .as_ref()
            .map(|tree| tree.root)
            .filter(|root| self.root != Some(*root));
        if new_root.is_some() {
            self.root = new_root;
        }

        let mut structure_changed = new_root.is_some();
        let mut changed_children = Vec::new();
        for (node_id, node) in update.nodes {
            match self.nodes.get_mut(&node_id) {
                Some(mirrored) => {
                    if mirrored.node == node {
                        continue;
                    }
                    let description = describe(&node, scale_factor);
                    apply_description(
                        &mut self.dom,
                        &mirrored.element,
                        &mirrored.description,
                        &description,
                    );
                    if mirrored.node.children() != node.children() {
                        changed_children.push(node_id);
                    }
                    mirrored.node = node;
                    mirrored.description = description;
                }
                None => {
                    let element = match self.dom.create_element(&element_id(node_id)) {
                        Ok(element) => element,
                        Err(error) => {
                            log::warn!(
                                "Failed to mirror accessibility node {node_id:?}: {error:#}"
                            );
                            continue;
                        }
                    };
                    let description = describe(&node, scale_factor);
                    apply_description(
                        &mut self.dom,
                        &element,
                        &ElementDescription::default(),
                        &description,
                    );
                    if !node.children().is_empty() {
                        changed_children.push(node_id);
                    }
                    self.nodes.insert(
                        node_id,
                        MirroredNode {
                            element,
                            node,
                            description,
                        },
                    );
                    structure_changed = true;
                }
            }
        }

        if structure_changed || !changed_children.is_empty() {
            self.remove_unreachable_nodes();
        }
        // Removals come first, so that children which only lost siblings are
        // already in order and stay in place.
        for node_id in changed_children {
            self.reorder_children(node_id);
        }
        if let Some(root) = new_root.and_then(|root| self.nodes.get(&root)) {
            self.dom.set_root(&root.element);
        }

        self.focus = Some(update.focus);
    }

    fn remove_unreachable_nodes(&mut self) {
        let mut reachable = HashSet::new();
        let mut pending: Vec<NodeId> = self.root.into_iter().collect();
        while let Some(node_id) = pending.pop() {
            if reachable.insert(node_id)
                && let Some(mirrored) = self.nodes.get(&node_id)
            {
                pending.extend(mirrored.node.children());
            }
        }
        let dom = &mut self.dom;
        self.nodes.retain(|node_id, mirrored| {
            let keep = reachable.contains(node_id);
            if !keep {
                dom.remove(&mirrored.element);
            }
            keep
        });
    }

    /// Moves the children of `node_id`'s element into the node's order,
    /// leaving elements that are already in place untouched so that
    /// assistive technology doesn't see them removed and reinserted.
    fn reorder_children(&mut self, node_id: NodeId) {
        let Some(parent) = self.nodes.get(&node_id) else {
            return;
        };
        let mut current = self.dom.first_child(&parent.element);
        for child_id in parent.node.children() {
            let Some(child) = self.nodes.get(child_id) else {
                continue;
            };
            if current.as_ref() == Some(&child.element) {
                current = self.dom.next_sibling(&child.element);
            } else {
                self.dom
                    .insert_before(&parent.element, &child.element, current.as_ref());
            }
        }
    }
}

fn apply_description<Dom: MirrorDom>(
    dom: &mut Dom,
    element: &Dom::Element,
    old: &ElementDescription,
    new: &ElementDescription,
) {
    for (name, value) in &new.attributes {
        let old_value = old
            .attributes
            .iter()
            .find(|(old_name, _)| old_name == name)
            .map(|(_, old_value)| old_value);
        if old_value != Some(value) {
            dom.set_attribute(element, name, value);
        }
    }
    for (name, _) in &old.attributes {
        if !new.attributes.iter().any(|(new_name, _)| new_name == name) {
            dom.remove_attribute(element, name);
        }
    }
    if old.text != new.text {
        dom.set_text(element, new.text.as_deref());
    }
    if old.bounds != new.bounds {
        dom.set_bounds(element, new.bounds);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use accesskit::{Rect, Tree, TreeId};
    use anyhow::{Context as _, Result};
    use std::collections::BTreeMap;

    #[derive(Default)]
    struct FakeElement {
        id: String,
        attributes: BTreeMap<String, String>,
        text: Option<String>,
        bounds: Option<Bounds<Pixels>>,
        parent: Option<usize>,
        children: Vec<usize>,
    }

    /// Elements are indices into `elements`. Every mutation of an element is
    /// logged to `operations`.
    #[derive(Default)]
    struct FakeDom {
        elements: Vec<FakeElement>,
        root: Option<usize>,
        operations: Vec<String>,
    }

    impl FakeDom {
        fn detach(&mut self, element: usize) {
            if let Some(parent) = self.elements[element].parent.take() {
                self.elements[parent]
                    .children
                    .retain(|child| *child != element);
            }
        }

        fn html(&self) -> String {
            let mut html = String::new();
            if let Some(root) = self.root {
                self.write_html(root, &mut html);
            }
            html
        }

        fn write_html(&self, element: usize, html: &mut String) {
            let element = &self.elements[element];
            html.push_str(&format!("<div id=\"{}\"", element.id));
            for (name, value) in &element.attributes {
                html.push_str(&format!(" {name}=\"{value}\""));
            }
            html.push('>');
            if let Some(text) = &element.text {
                html.push_str(text);
            }
            for child in &element.children {
                self.write_html(*child, html);
            }
            html.push_str("</div>");
        }

        fn element(&self, id: u64) -> Result<&FakeElement> {
            let id = element_id(NodeId(id));
            self.elements
                .iter()
                .find(|element| element.id == id)
                .with_context(|| format!("no element {id}"))
        }
    }

    impl MirrorDom for FakeDom {
        type Element = usize;

        fn create_element(&mut self, id: &str) -> anyhow::Result<usize> {
            self.elements.push(FakeElement {
                id: id.to_string(),
                ..FakeElement::default()
            });
            Ok(self.elements.len() - 1)
        }

        fn set_attribute(&mut self, element: &usize, name: &str, value: &str) {
            self.operations
                .push(format!("set {} {name}={value}", self.elements[*element].id));
            self.elements[*element]
                .attributes
                .insert(name.to_string(), value.to_string());
        }

        fn remove_attribute(&mut self, element: &usize, name: &str) {
            self.operations
                .push(format!("remove {} {name}", self.elements[*element].id));
            self.elements[*element].attributes.remove(name);
        }

        fn set_text(&mut self, element: &usize, text: Option<&str>) {
            self.operations
                .push(format!("text {} {text:?}", self.elements[*element].id));
            self.elements[*element].text = text.map(str::to_string);
        }

        fn set_bounds(&mut self, element: &usize, bounds: Option<Bounds<Pixels>>) {
            self.operations
                .push(format!("bounds {}", self.elements[*element].id));
            self.elements[*element].bounds = bounds;
        }

        fn first_child(&self, parent: &usize) -> Option<usize> {
            self.elements[*parent].children.first().copied()
        }

        fn next_sibling(&self, element: &usize) -> Option<usize> {
            let siblings = &self.elements[self.elements[*element].parent?].children;
            let index = siblings.iter().position(|sibling| sibling == element)?;
            siblings.get(index + 1).copied()
        }

        fn insert_before(&mut self, parent: &usize, child: &usize, reference: Option<&usize>) {
            self.operations.push(format!(
                "insert {} into {}",
                self.elements[*child].id, self.elements[*parent].id
            ));
            self.detach(*child);
            let children = &mut self.elements[*parent].children;
            let index = reference
                .and_then(|reference| children.iter().position(|child| child == reference))
                .unwrap_or(children.len());
            children.insert(index, *child);
            self.elements[*child].parent = Some(*parent);
        }

        fn remove(&mut self, element: &usize) {
            self.operations
                .push(format!("remove {}", self.elements[*element].id));
            self.detach(*element);
        }

        fn set_root(&mut self, root: &usize) {
            self.operations
                .push(format!("root {}", self.elements[*root].id));
            self.root = Some(*root);
        }
    }

    fn node(role: Role, children: &[u64]) -> Node {
        let mut node = Node::new(role);
        node.set_children(children.iter().copied().map(NodeId).collect::<Vec<_>>());
        node
    }

    fn label(text: &str) -> Node {
        let mut node = Node::new(Role::Label);
        node.set_value(text);
        node
    }

    fn tree_update(nodes: Vec<(u64, Node)>, focus: u64) -> TreeUpdate {
        TreeUpdate {
            nodes: nodes
                .into_iter()
                .map(|(node_id, node)| (NodeId(node_id), node))
                .collect(),
            tree: Some(Tree::new(NodeId(0))),
            tree_id: TreeId::ROOT,
            focus: NodeId(focus),
        }
    }

    fn attributes(node: &Node) -> BTreeMap<&'static str, String> {
        describe(node, 1.).attributes.into_iter().collect()
    }

    #[test]
    fn element_ids_round_trip() {
        assert_eq!(element_id(NodeId(42)), "gpui-a11y-42");
        assert_eq!(node_id_for_element_id("gpui-a11y-42"), Some(NodeId(42)));
        assert_eq!(node_id_for_element_id("gpui-a11y-"), None);
        assert_eq!(node_id_for_element_id("other-42"), None);
    }

    #[test]
    fn roles_map_to_aria_roles() {
        assert_eq!(aria_role(Role::Button), Some("button"));
        assert_eq!(aria_role(Role::DefaultButton), Some("button"));
        assert_eq!(aria_role(Role::CheckBox), Some("checkbox"));
        assert_eq!(aria_role(Role::Image), Some("img"));
        assert_eq!(aria_role(Role::ListBoxOption), Some("option"));
        assert_eq!(aria_role(Role::ProgressIndicator), Some("progressbar"));
        assert_eq!(aria_role(Role::MultilineTextInput), Some("textbox"));
        assert_eq!(aria_role(Role::SearchInput), Some("searchbox"));
        assert_eq!(aria_role(Role::NumberInput), Some("spinbutton"));
        assert_eq!(aria_role(Role::Splitter), Some("separator"));
        for generic in [
            Role::Unknown,
            Role::GenericContainer,
            Role::Window,
            Role::Label,
            Role::TextRun,
        ] {
            assert_eq!(aria_role(generic), None, "{generic:?}");
        }
    }

    #[test]
    fn states_and_properties_map_to_aria_attributes() {
        let mut checkbox = Node::new(Role::CheckBox);
        checkbox.set_label("Subscribe");
        checkbox.set_description("Weekly");
        checkbox.set_toggled(Toggled::Mixed);
        checkbox.set_disabled();
        checkbox.set_position_in_set(0);
        checkbox.set_size_of_set(3);
        checkbox.set_described_by(vec![NodeId(7), NodeId(8)]);
        checkbox.add_action(Action::Focus);
        assert_eq!(
            attributes(&checkbox),
            BTreeMap::from([
                ("role", "checkbox".to_string()),
                ("aria-label", "Subscribe".to_string()),
                ("aria-description", "Weekly".to_string()),
                ("aria-checked", "mixed".to_string()),
                ("aria-disabled", "true".to_string()),
                ("aria-posinset", "1".to_string()),
                ("aria-setsize", "3".to_string()),
                ("aria-describedby", "gpui-a11y-7 gpui-a11y-8".to_string()),
                ("tabindex", "-1".to_string()),
            ])
        );

        let mut toggle_button = Node::new(Role::Button);
        toggle_button.set_toggled(Toggled::True);
        toggle_button.set_expanded(false);
        assert_eq!(
            attributes(&toggle_button),
            BTreeMap::from([
                ("role", "button".to_string()),
                ("aria-pressed", "true".to_string()),
                ("aria-expanded", "false".to_string()),
            ])
        );

        let mut slider = Node::new(Role::Slider);
        slider.set_numeric_value(0.5);
        slider.set_min_numeric_value(0.);
        slider.set_max_numeric_value(1.);
        slider.set_value("Half");
        slider.set_orientation(accesskit::Orientation::Vertical);
        assert_eq!(
            attributes(&slider),
            BTreeMap::from([
                ("role", "slider".to_string()),
                ("aria-valuetext", "Half".to_string()),
                ("aria-valuenow", "0.5".to_string()),
                ("aria-valuemin", "0".to_string()),
                ("aria-valuemax", "1".to_string()),
                ("aria-orientation", "vertical".to_string()),
            ])
        );

        let mut cell = Node::new(Role::GridCell);
        cell.set_row_index(0);
        cell.set_column_index(2);
        cell.set_selected(true);
        cell.set_aria_current(accesskit::AriaCurrent::Page);
        assert_eq!(
            attributes(&cell),
            BTreeMap::from([
                ("role", "gridcell".to_string()),
                ("aria-rowindex", "1".to_string()),
                ("aria-colindex", "3".to_string()),
                ("aria-selected", "true".to_string()),
                ("aria-current", "page".to_string()),
            ])
        );
    }

    #[test]
    fn values_become_content_except_for_passwords() {
        assert_eq!(describe(&label("Hello"), 1.).text.as_deref(), Some("Hello"));

        let mut input = Node::new(Role::MultilineTextInput);
        input.set_value("Draft");
        let description = describe(&input, 1.);
        assert_eq!(description.text.as_deref(), Some("Draft"));
        assert!(
            description
                .attributes
                .contains(&("aria-multiline", "true".to_string()))
        );

        let mut password = Node::new(Role::PasswordInput);
        password.set_value("hunter2");
        let description = describe(&password, 1.);
        assert_eq!(description.text, None);
        assert!(
            description
                .attributes
                .iter()
                .all(|(_, value)| value != "hunter2")
        );

        let mut button = Node::new(Role::Button);
        button.set_value("Ignored");
        assert_eq!(describe(&button, 1.).text, None);
    }

    #[test]
    fn bounds_are_converted_to_css_pixels() {
        let mut button = Node::new(Role::Button);
        button.set_bounds(Rect {
            x0: 20.,
            y0: 40.,
            x1: 220.,
            y1: 100.,
        });
        assert_eq!(
            describe(&button, 2.).bounds,
            Some(Bounds::new(
                point(px(10.), px(20.)),
                size(px(100.), px(30.))
            ))
        );
        assert_eq!(describe(&Node::new(Role::Window), 2.).bounds, None);
    }

    #[test]
    fn keys_map_to_supported_range_actions() {
        let mut slider = Node::new(Role::Slider);
        slider.add_action(Action::Increment);
        assert_eq!(action_for_key(&slider, "ArrowUp"), Some(Action::Increment));
        assert_eq!(
            action_for_key(&slider, "ArrowRight"),
            Some(Action::Increment)
        );
        assert_eq!(action_for_key(&slider, "ArrowDown"), None);
        assert_eq!(action_for_key(&slider, "Enter"), None);
        slider.add_action(Action::Decrement);
        assert_eq!(
            action_for_key(&slider, "ArrowLeft"),
            Some(Action::Decrement)
        );
    }

    fn initial_tree() -> A11yTree<FakeDom> {
        let mut tree = A11yTree::new(FakeDom::default());
        let mut button = node(Role::Button, &[3]);
        button.set_label("Play");
        tree.update(
            tree_update(
                vec![
                    (0, node(Role::Window, &[1, 2])),
                    (1, label("Title")),
                    (2, button),
                    (3, label("Play")),
                ],
                0,
            ),
            1.,
        );
        tree
    }

    #[test]
    fn initial_update_builds_the_tree() {
        let tree = initial_tree();
        assert_eq!(
            tree.dom.html(),
            "<div id=\"gpui-a11y-0\">\
                <div id=\"gpui-a11y-1\">Title</div>\
                <div id=\"gpui-a11y-2\" aria-label=\"Play\" role=\"button\">\
                    <div id=\"gpui-a11y-3\">Play</div>\
                </div>\
            </div>"
        );
        assert_eq!(tree.focused_element_id(), None);
    }

    #[test]
    fn unchanged_nodes_are_not_touched() {
        let mut tree = initial_tree();
        tree.dom.operations.clear();
        let mut button = node(Role::Button, &[3]);
        button.set_label("Play");
        tree.update(
            tree_update(
                vec![
                    (0, node(Role::Window, &[1, 2])),
                    (1, label("Title")),
                    (2, button),
                    (3, label("Play")),
                ],
                0,
            ),
            1.,
        );
        assert_eq!(tree.dom.operations, Vec::<String>::new());
    }

    #[test]
    fn changed_properties_are_applied_individually() {
        let mut tree = initial_tree();
        tree.dom.operations.clear();
        let mut button = node(Role::Button, &[3]);
        button.set_disabled();
        button.add_action(Action::Focus);
        tree.update(tree_update(vec![(2, button), (1, label("Paused"))], 2), 1.);
        assert_eq!(
            tree.dom.operations,
            [
                "set gpui-a11y-2 aria-disabled=true",
                "set gpui-a11y-2 tabindex=-1",
                "remove gpui-a11y-2 aria-label",
                "text gpui-a11y-1 Some(\"Paused\")",
            ]
        );
        assert_eq!(tree.focused_element_id().as_deref(), Some("gpui-a11y-2"));
        assert!(
            tree.node(NodeId(2))
                .is_some_and(|node| node.supports_action(Action::Focus))
        );
    }

    #[test]
    fn structural_changes_keep_surviving_elements() -> Result<()> {
        let mut tree = initial_tree();
        let play_label = tree.nodes.get(&NodeId(3)).context("missing label")?.element;
        tree.dom.operations.clear();

        // The label moves from the button to the window, ahead of the title,
        // and the button goes away.
        tree.update(tree_update(vec![(0, node(Role::Window, &[3, 1]))], 0), 1.);
        assert_eq!(
            tree.dom.html(),
            "<div id=\"gpui-a11y-0\">\
                <div id=\"gpui-a11y-3\">Play</div>\
                <div id=\"gpui-a11y-1\">Title</div>\
            </div>"
        );
        assert_eq!(
            tree.dom.operations,
            ["remove gpui-a11y-2", "insert gpui-a11y-3 into gpui-a11y-0"]
        );
        assert_eq!(
            tree.nodes.get(&NodeId(3)).map(|mirrored| mirrored.element),
            Some(play_label)
        );
        assert!(!tree.nodes.contains_key(&NodeId(2)));
        Ok(())
    }

    #[test]
    fn nodes_outside_the_tree_are_dropped() {
        let mut tree = initial_tree();
        tree.update(tree_update(vec![(4, label("Orphan"))], 0), 1.);
        assert!(!tree.nodes.contains_key(&NodeId(4)));
        assert_eq!(tree.nodes.len(), 4);
    }

    #[test]
    fn reordering_moves_as_few_elements_as_needed() {
        let mut tree = A11yTree::new(FakeDom::default());
        tree.update(
            tree_update(
                vec![
                    (0, node(Role::List, &[1, 2, 3, 4])),
                    (1, label("a")),
                    (2, label("b")),
                    (3, label("c")),
                    (4, label("d")),
                ],
                0,
            ),
            1.,
        );
        tree.dom.operations.clear();
        tree.update(
            tree_update(vec![(0, node(Role::List, &[4, 1, 2, 3]))], 0),
            1.,
        );
        assert_eq!(tree.dom.operations, ["insert gpui-a11y-4 into gpui-a11y-0"]);
        assert_eq!(
            tree.dom.html(),
            "<div id=\"gpui-a11y-0\" role=\"list\">\
                <div id=\"gpui-a11y-4\">d</div>\
                <div id=\"gpui-a11y-1\">a</div>\
                <div id=\"gpui-a11y-2\">b</div>\
                <div id=\"gpui-a11y-3\">c</div>\
            </div>"
        );
    }

    #[test]
    fn scale_factor_changes_reposition_every_element() -> Result<()> {
        let mut button = Node::new(Role::Button);
        button.set_bounds(Rect {
            x0: 10.,
            y0: 10.,
            x1: 30.,
            y1: 20.,
        });
        let mut tree = A11yTree::new(FakeDom::default());
        tree.update(
            tree_update(vec![(0, node(Role::Window, &[1])), (1, button.clone())], 0),
            1.,
        );
        tree.update(tree_update(vec![], 0), 2.);
        assert_eq!(
            tree.dom.element(1)?.bounds,
            Some(Bounds::new(point(px(5.), px(5.)), size(px(10.), px(5.))))
        );
        Ok(())
    }
}
