use std::default::Default;
use std::ops::Range;

use x11rb::protocol::{Event, xproto};
use xim::{
    AHashMap, AttributeName, CaretDirection, CaretStyle, Client, ClientError, ClientHandler,
    Feedback, InputStyle, PreeditDrawStatus,
};

pub enum XimCallbackEvent {
    XimXEvent(x11rb::protocol::Event),
    /// The composed text, with the range to select within it in UTF-16 code units.
    XimPreeditEvent(xproto::Window, String, Option<Range<usize>>),
    XimCommitEvent(xproto::Window, String),
    XimPreeditDoneEvent(xproto::Window),
}

pub struct XimHandler {
    pub im_id: u16,
    pub ic_id: u16,
    pub connected: bool,
    pub window: xproto::Window,
    pub last_callback_event: Option<XimCallbackEvent>,
    preedit: Preedit,
}

impl XimHandler {
    pub fn new() -> Self {
        Self {
            im_id: Default::default(),
            ic_id: Default::default(),
            connected: false,
            window: Default::default(),
            last_callback_event: None,
            preedit: Preedit::default(),
        }
    }

    /// Forgets the composed text, for when the input context is reset.
    pub fn reset_preedit(&mut self) {
        self.preedit = Preedit::default();
    }

    fn preedit_event(&self) -> XimCallbackEvent {
        XimCallbackEvent::XimPreeditEvent(
            self.window,
            self.preedit.text(),
            self.preedit.selected_range_utf16(),
        )
    }
}

impl<C: Client<XEvent = xproto::KeyPressEvent>> ClientHandler<C> for XimHandler {
    fn handle_connect(&mut self, client: &mut C) -> Result<(), ClientError> {
        client.open("C")
    }

    fn handle_open(&mut self, client: &mut C, input_method_id: u16) -> Result<(), ClientError> {
        self.im_id = input_method_id;

        client.get_im_values(input_method_id, &[AttributeName::QueryInputStyle])
    }

    fn handle_get_im_values(
        &mut self,
        client: &mut C,
        input_method_id: u16,
        _attributes: AHashMap<AttributeName, Vec<u8>>,
    ) -> Result<(), ClientError> {
        let ic_attributes = client
            .build_ic_attributes()
            .push(AttributeName::InputStyle, InputStyle::PREEDIT_CALLBACKS)
            .push(AttributeName::ClientWindow, self.window)
            .push(AttributeName::FocusWindow, self.window)
            .build();
        client.create_ic(input_method_id, ic_attributes)
    }

    fn handle_create_ic(
        &mut self,
        _client: &mut C,
        _input_method_id: u16,
        input_context_id: u16,
    ) -> Result<(), ClientError> {
        self.connected = true;
        self.ic_id = input_context_id;
        Ok(())
    }

    fn handle_commit(
        &mut self,
        _client: &mut C,
        _input_method_id: u16,
        _input_context_id: u16,
        text: &str,
    ) -> Result<(), ClientError> {
        self.last_callback_event = Some(XimCallbackEvent::XimCommitEvent(
            self.window,
            String::from(text),
        ));
        Ok(())
    }

    fn handle_forward_event(
        &mut self,
        _client: &mut C,
        _input_method_id: u16,
        _input_context_id: u16,
        _flag: xim::ForwardEventFlag,
        xev: C::XEvent,
    ) -> Result<(), ClientError> {
        match xev.response_type {
            x11rb::protocol::xproto::KEY_PRESS_EVENT => {
                self.last_callback_event = Some(XimCallbackEvent::XimXEvent(Event::KeyPress(xev)));
            }
            x11rb::protocol::xproto::KEY_RELEASE_EVENT => {
                self.last_callback_event =
                    Some(XimCallbackEvent::XimXEvent(Event::KeyRelease(xev)));
            }
            _ => {}
        }
        Ok(())
    }

    fn handle_close(&mut self, client: &mut C, _input_method_id: u16) -> Result<(), ClientError> {
        client.disconnect()
    }

    fn handle_preedit_start(
        &mut self,
        _client: &mut C,
        _input_method_id: u16,
        _input_context_id: u16,
    ) -> Result<(), ClientError> {
        self.preedit = Preedit::default();
        Ok(())
    }

    fn handle_preedit_draw(
        &mut self,
        _client: &mut C,
        _input_method_id: u16,
        _input_context_id: u16,
        caret: i32,
        chg_first: i32,
        chg_len: i32,
        status: PreeditDrawStatus,
        preedit_string: &str,
        feedbacks: Vec<Feedback>,
    ) -> Result<(), ClientError> {
        self.preedit.draw(
            caret,
            chg_first,
            chg_len,
            status,
            preedit_string,
            &feedbacks,
        );
        self.last_callback_event = Some(self.preedit_event());
        Ok(())
    }

    fn handle_preedit_caret(
        &mut self,
        _client: &mut C,
        _input_method_id: u16,
        _input_context_id: u16,
        position: &mut i32,
        direction: CaretDirection,
        _style: CaretStyle,
    ) -> Result<(), ClientError> {
        // GTK, too, only supports moving the caret to an absolute position.
        if direction != CaretDirection::AbsolutePosition {
            log::warn!("Unsupported XIM preedit caret movement: {direction:?}");
            return Ok(());
        }
        self.preedit.caret = clamp_position(*position, self.preedit.characters.len());
        self.last_callback_event = Some(self.preedit_event());
        Ok(())
    }

    fn handle_preedit_done(
        &mut self,
        _client: &mut C,
        _input_method_id: u16,
        _input_context_id: u16,
    ) -> Result<(), ClientError> {
        self.preedit = Preedit::default();
        self.last_callback_event = Some(XimCallbackEvent::XimPreeditDoneEvent(self.window));
        Ok(())
    }
}

/// XIMReverse, and XIMPrimary and XIMTertiary, which input methods use
/// interchangeably with it, mark text the input method has selected, such as
/// the clause being converted. XIMUnderline and XIMSecondary mark the rest of
/// the composed text, and XIMHighlight is plain text.
const SELECTED_FEEDBACK: Feedback = Feedback::REVERSE
    .union(Feedback::PRIMARY)
    .union(Feedback::TERTIARY);

/// The text an input method is composing. XIM sends it as edits to the text
/// it sent before, with positions counted in characters.
#[derive(Default)]
struct Preedit {
    characters: Vec<(char, Feedback)>,
    caret: usize,
}

impl Preedit {
    /// Replaces the `change_length` characters at `change_first` with `text`,
    /// or only restyles them when the input method sends feedback alone.
    fn draw(
        &mut self,
        caret: i32,
        change_first: i32,
        change_length: i32,
        status: PreeditDrawStatus,
        text: &str,
        feedbacks: &[Feedback],
    ) {
        let start = clamp_position(change_first, self.characters.len());
        let end = start + clamp_position(change_length, self.characters.len() - start);
        if !status.contains(PreeditDrawStatus::NO_STRING) {
            let feedbacks = feedbacks
                .iter()
                .copied()
                .chain(std::iter::repeat(Feedback::empty()));
            self.characters
                .splice(start..end, text.chars().zip(feedbacks));
        } else if feedbacks.is_empty() {
            self.characters.drain(start..end);
        } else {
            for ((_, feedback), new_feedback) in
                self.characters[start..end].iter_mut().zip(feedbacks)
            {
                *feedback = *new_feedback;
            }
        }
        self.caret = clamp_position(caret, self.characters.len());
    }

    fn text(&self) -> String {
        self.characters
            .iter()
            .map(|(character, _)| character)
            .collect()
    }

    /// The text the input method has selected, or else its caret.
    fn selected_range_utf16(&self) -> Option<Range<usize>> {
        if self.characters.is_empty() {
            return None;
        }
        let is_selected =
            |(_, feedback): &&(char, Feedback)| feedback.intersects(SELECTED_FEEDBACK);
        let range = match self.characters.iter().position(|entry| is_selected(&entry)) {
            Some(start) => {
                let length = self.characters[start..]
                    .iter()
                    .take_while(is_selected)
                    .count();
                start..start + length
            }
            None => self.caret..self.caret,
        };
        let utf16_offset = |position: usize| -> usize {
            self.characters[..position]
                .iter()
                .map(|(character, _)| character.len_utf16())
                .sum()
        };
        Some(utf16_offset(range.start)..utf16_offset(range.end))
    }
}

fn clamp_position(position: i32, max: usize) -> usize {
    usize::try_from(position).unwrap_or(0).min(max)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn draw(preedit: &mut Preedit, caret: i32, change: Range<i32>, text: &str) {
        let feedbacks = vec![Feedback::UNDERLINE; text.chars().count()];
        preedit.draw(
            caret,
            change.start,
            change.end - change.start,
            PreeditDrawStatus::empty(),
            text,
            &feedbacks,
        );
    }

    #[test]
    fn preedit_draw_edits_the_previous_text() {
        let mut preedit = Preedit::default();
        draw(&mut preedit, 2, 0..0, "ni");
        draw(&mut preedit, 5, 2..2, "hao");
        assert_eq!(preedit.text(), "nihao");
        draw(&mut preedit, 2, 0..5, "你好");
        assert_eq!(preedit.text(), "你好");
        draw(&mut preedit, 1, 1..2, "");
        assert_eq!(preedit.text(), "你");

        // Ranges past the end of the text are clamped to it.
        draw(&mut preedit, 9, 4..9, "们");
        assert_eq!(preedit.text(), "你们");
        assert_eq!(preedit.caret, 2);
    }

    #[test]
    fn preedit_draw_without_string() {
        let mut preedit = Preedit::default();
        draw(&mut preedit, 3, 0..0, "abc");

        preedit.draw(
            3,
            1,
            2,
            PreeditDrawStatus::NO_STRING,
            "",
            &[Feedback::REVERSE, Feedback::REVERSE],
        );
        assert_eq!(preedit.text(), "abc");
        assert_eq!(preedit.selected_range_utf16(), Some(1..3));

        preedit.draw(
            0,
            0,
            3,
            PreeditDrawStatus::NO_STRING | PreeditDrawStatus::NO_FEEDBACK,
            "",
            &[],
        );
        assert_eq!(preedit.text(), "");
        assert_eq!(preedit.selected_range_utf16(), None);
    }

    #[test]
    fn preedit_selection_is_in_utf16() {
        let mut preedit = Preedit::default();
        draw(&mut preedit, 2, 0..0, "😀é");
        assert_eq!(preedit.selected_range_utf16(), Some(3..3));
        draw(&mut preedit, 1, 0..2, "😀é");
        assert_eq!(preedit.selected_range_utf16(), Some(2..2));

        preedit.draw(
            2,
            0,
            2,
            PreeditDrawStatus::empty(),
            "日本語",
            &[Feedback::UNDERLINE, Feedback::REVERSE, Feedback::REVERSE],
        );
        assert_eq!(preedit.selected_range_utf16(), Some(1..3));
    }
}
