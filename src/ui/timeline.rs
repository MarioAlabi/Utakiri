use crate::theme::Palette;
use crate::types::{IdStatus, SongSegment, format_timestamp};
use eframe::egui::{self, Color32, CornerRadius, CursorIcon, Pos2, Rect, Sense, Stroke, Vec2};

#[derive(Debug, Clone, Copy)]
enum DragMode {
    StartEdge(usize),
    EndEdge(usize),
    MoveBody {
        idx: usize,
        grab_offset_secs: f64,
        duration_secs: f64,
    },
}

/// State for zooming and scrubbing the interactive audio timeline.
#[derive(Debug, Clone)]
pub struct TimelineState {
    pub zoom: f32,
    pub scroll_ratio: f32,
    pub playhead_secs: f64,
    drag_mode: Option<DragMode>,
}

impl Default for TimelineState {
    fn default() -> Self {
        Self {
            zoom: 1.0,
            scroll_ratio: 0.0,
            playhead_secs: 0.0,
            drag_mode: None,
        }
    }
}

impl TimelineState {
    /// Jump playhead to `start_secs` and pan the zoomed timeline so `[start_secs, end_secs]` is visible.
    pub fn focus_segment(&mut self, start_secs: f64, end_secs: f64, duration_secs: f64) {
        self.playhead_secs = if duration_secs > 0.0 {
            start_secs.clamp(0.0, duration_secs)
        } else {
            start_secs.max(0.0)
        };
        if duration_secs > 0.0 && self.zoom > 1.01 {
            let vis_dur = duration_secs / self.zoom as f64;
            let max_start = (duration_secs - vis_dur).max(0.0);
            if max_start > 1e-6 {
                let seg_dur = (end_secs - start_secs).max(0.0);
                let target_vis_start = if seg_dur >= vis_dur {
                    start_secs
                } else {
                    0.5 * (start_secs + end_secs) - 0.5 * vis_dur
                };
                self.scroll_ratio = (target_vis_start / max_start).clamp(0.0, 1.0) as f32;
            }
        }
    }
}

pub enum TimelineAction {
    None,
    Seek(f64),
    Select { idx: usize, seek_secs: f64 },
    SegmentEdited(usize),
}

/// Draw the interactive waveform + song segment blocks + draggable handles & body move.
pub fn draw_timeline(
    ui: &mut egui::Ui,
    state: &mut TimelineState,
    peaks: &[(f32, f32)],
    duration_secs: f64,
    segments: &mut [SongSegment],
    selected_idx: Option<usize>,
    drop_hint: &str,
) -> TimelineAction {
    let mut action = TimelineAction::None;

    if duration_secs <= 0.0 {
        let (rect, _) = ui.allocate_exact_size(
            egui::vec2(ui.available_width(), 138.0),
            Sense::hover(),
        );
        ui.painter().rect(
            rect,
            CornerRadius::same(8),
            Palette::BG_BASE,
            Stroke::new(1.0_f32, Palette::BORDER),
            egui::StrokeKind::Inside,
        );
        ui.painter().text(
            rect.center(),
            egui::Align2::CENTER_CENTER,
            drop_hint,
            egui::FontId::proportional(14.0),
            Palette::TEXT_MUTED,
        );
        return action;
    }

    // Zoom & position controls bar
    ui.horizontal(|ui| {
        ui.label(
            egui::RichText::new(format!("⏱ {}", format_timestamp(state.playhead_secs)))
                .monospace()
                .color(Palette::ACCENT_CYAN),
        );
        ui.separator();
        ui.label(egui::RichText::new("Zoom").size(12.0).color(Palette::TEXT_MUTED));
        ui.add(egui::Slider::new(&mut state.zoom, 1.0..=24.0).show_value(false));
        if state.zoom > 1.01 {
            ui.label(egui::RichText::new("Pan").size(12.0).color(Palette::TEXT_MUTED));
            ui.add(egui::Slider::new(&mut state.scroll_ratio, 0.0..=1.0).show_value(false));
        } else {
            state.scroll_ratio = 0.0;
        }
    });

    let avail_w = ui.available_width();
    let height = 140.0_f32;
    let (rect, response) = ui.allocate_exact_size(
        egui::vec2(avail_w, height),
        Sense::click_and_drag(),
    );

    let painter = ui.painter_at(rect);
    painter.rect(
        rect,
        CornerRadius::same(8),
        Palette::BG_BASE,
        Stroke::new(1.0_f32, Palette::BORDER),
        egui::StrokeKind::Inside,
    );

    let ruler_h = 22.0_f32;
    let wave_rect = Rect::from_min_max(
        Pos2::new(rect.left(), rect.top() + ruler_h),
        rect.right_bottom(),
    );

    // Compute visible time window [vis_start, vis_end]
    let vis_dur = duration_secs / state.zoom as f64;
    let max_start = (duration_secs - vis_dur).max(0.0);
    let vis_start = max_start * state.scroll_ratio as f64;
    let vis_end = vis_start + vis_dur;

    let time_to_x = |t: f64| -> f32 {
        let norm = ((t - vis_start) / vis_dur.max(1e-6)) as f32;
        rect.left() + norm * rect.width()
    };
    let x_to_time = |x: f32| -> f64 {
        let norm = ((x - rect.left()) / rect.width().max(1.0)).clamp(0.0, 1.0) as f64;
        (vis_start + norm * vis_dur).clamp(0.0, duration_secs)
    };

    // Wheel zoom on hover
    if response.hovered() {
        let scroll_delta = ui.input(|i| i.smooth_scroll_delta.y);
        if scroll_delta.abs() > 0.5 {
            let factor = if scroll_delta > 0.0 { 1.15 } else { 0.87 };
            state.zoom = (state.zoom * factor).clamp(1.0, 24.0);
        }
    }

    // Time ruler ticks
    painter.line_segment(
        [
            Pos2::new(rect.left(), rect.top() + ruler_h),
            Pos2::new(rect.right(), rect.top() + ruler_h),
        ],
        Stroke::new(1.0_f32, Palette::BORDER),
    );
    let tick_step = choose_tick_step(vis_dur);
    let first_tick = (vis_start / tick_step).ceil() * tick_step;
    let mut t = first_tick;
    while t <= vis_end {
        let x = time_to_x(t);
        painter.line_segment(
            [
                Pos2::new(x, rect.top() + ruler_h - 6.0),
                Pos2::new(x, rect.top() + ruler_h),
            ],
            Stroke::new(1.0_f32, Palette::TEXT_MUTED),
        );
        painter.text(
            Pos2::new(x + 3.0, rect.top() + 3.0),
            egui::Align2::LEFT_TOP,
            format_timestamp(t),
            egui::FontId::monospace(10.5),
            Palette::TEXT_MUTED,
        );
        t += tick_step;
    }

    // Waveform peaks
    if !peaks.is_empty() {
        let mid_y = wave_rect.center().y;
        let half_h = (wave_rect.height() * 0.44).max(4.0);
        let n_cols = (rect.width() / 2.0).floor().max(1.0) as usize;
        for col in 0..n_cols {
            let t0 = vis_start + (col as f64 / n_cols as f64) * vis_dur;
            let idx = ((t0 / duration_secs) * peaks.len() as f64)
                .floor()
                .clamp(0.0, (peaks.len() - 1) as f64) as usize;
            let (min_v, max_v) = peaks[idx];
            let x = rect.left() + col as f32 * 2.0;
            let y_top = mid_y - max_v.abs().min(1.0) * half_h;
            let y_bot = mid_y + min_v.abs().min(1.0) * half_h;
            let in_seg = segments.iter().any(|s| s.enabled && t0 >= s.start_secs && t0 <= s.end_secs);
            let col_color = if in_seg {
                Palette::WAVEFORM_ACTIVE
            } else {
                Palette::WAVEFORM_BAR
            };
            painter.line_segment(
                [Pos2::new(x, y_top), Pos2::new(x, y_bot.max(y_top + 1.0))],
                Stroke::new(1.5_f32, col_color),
            );
        }
    }

    // Song segment overlays
    for (idx, seg) in segments.iter().enumerate() {
        if seg.end_secs < vis_start || seg.start_secs > vis_end {
            continue;
        }
        let x1 = time_to_x(seg.start_secs).max(rect.left());
        let x2 = time_to_x(seg.end_secs).min(rect.right());
        if x2 <= x1 + 1.0 {
            continue;
        }
        let seg_rect = Rect::from_min_max(
            Pos2::new(x1, wave_rect.top() + 3.0),
            Pos2::new(x2, wave_rect.bottom() - 3.0),
        );
        let is_selected = selected_idx == Some(idx);
        let base_col = segment_accent(seg);
        let alpha = if !seg.enabled {
            24
        } else if is_selected {
            72
        } else {
            42
        };
        let fill = Color32::from_rgba_unmultiplied(base_col.r(), base_col.g(), base_col.b(), alpha);
        let border_w = if is_selected { 2.0_f32 } else { 1.0_f32 };
        painter.rect(
            seg_rect,
            CornerRadius::same(5),
            fill,
            Stroke::new(border_w, base_col),
            egui::StrokeKind::Inside,
        );

        // Edge grab handles for selected segment
        if is_selected {
            for edge_x in [x1, x2] {
                painter.rect_filled(
                    Rect::from_center_size(
                        Pos2::new(edge_x, seg_rect.center().y),
                        Vec2::new(6.0, 26.0),
                    ),
                    CornerRadius::same(2),
                    base_col,
                );
            }
        }

        if seg_rect.width() > 38.0 {
            let label = if seg.title.trim().is_empty() {
                format!("#{:02}", seg.id)
            } else {
                seg.title.clone()
            };
            painter.text(
                Pos2::new(seg_rect.left() + 6.0, seg_rect.top() + 5.0),
                egui::Align2::LEFT_TOP,
                label,
                egui::FontId::proportional(11.5),
                Palette::TEXT_PRIMARY,
            );
        }
    }

    // Playhead line
    if state.playhead_secs >= vis_start && state.playhead_secs <= vis_end {
        let px = time_to_x(state.playhead_secs);
        painter.line_segment(
            [Pos2::new(px, rect.top()), Pos2::new(px, rect.bottom())],
            Stroke::new(1.8_f32, Palette::ACCENT_CYAN),
        );
    }

    // Cursor hints for resizing edges or moving the selected song block
    if let Some(hover_pos) = response.hover_pos()
        && let Some(sel) = selected_idx
        && let Some(seg) = segments.get(sel)
        && hover_pos.y >= wave_rect.top()
    {
        let x1 = time_to_x(seg.start_secs);
        let x2 = time_to_x(seg.end_secs);
        if (hover_pos.x - x1).abs() <= 9.0 || (hover_pos.x - x2).abs() <= 9.0 {
            ui.ctx().set_cursor_icon(CursorIcon::ResizeHorizontal);
        } else if hover_pos.x > x1 + 9.0 && hover_pos.x < x2 - 9.0 {
            ui.ctx().set_cursor_icon(if state.drag_mode.is_some() {
                CursorIcon::Grabbing
            } else {
                CursorIcon::Grab
            });
        }
    }

    // Handle pointer interactions (drag edges, drag whole block, or click to select/seek)
    if let Some(pointer_pos) = response.interact_pointer_pos() {
        if response.drag_started()
            && let Some(sel) = selected_idx
            && let Some(seg) = segments.get(sel)
            && pointer_pos.y >= wave_rect.top()
        {
            let x1 = time_to_x(seg.start_secs);
            let x2 = time_to_x(seg.end_secs);
            if (pointer_pos.x - x1).abs() <= 10.0 {
                state.drag_mode = Some(DragMode::StartEdge(sel));
            } else if (pointer_pos.x - x2).abs() <= 10.0 {
                state.drag_mode = Some(DragMode::EndEdge(sel));
            } else if pointer_pos.x > x1 && pointer_pos.x < x2 {
                let grab_t = x_to_time(pointer_pos.x);
                state.drag_mode = Some(DragMode::MoveBody {
                    idx: sel,
                    grab_offset_secs: grab_t - seg.start_secs,
                    duration_secs: seg.duration_secs(),
                });
            }
        }

        if response.dragged()
            && let Some(mode) = state.drag_mode
        {
            let t = x_to_time(pointer_pos.x);
            match mode {
                DragMode::StartEdge(idx) => {
                    if let Some(seg) = segments.get_mut(idx) {
                        seg.start_secs = t.min(seg.end_secs - 5.0).max(0.0);
                        action = TimelineAction::SegmentEdited(idx);
                    }
                }
                DragMode::EndEdge(idx) => {
                    if let Some(seg) = segments.get_mut(idx) {
                        seg.end_secs = t.max(seg.start_secs + 5.0).min(duration_secs);
                        action = TimelineAction::SegmentEdited(idx);
                    }
                }
                DragMode::MoveBody {
                    idx,
                    grab_offset_secs,
                    duration_secs: seg_dur,
                } => {
                    if let Some(seg) = segments.get_mut(idx) {
                        let max_s = (duration_secs - seg_dur).max(0.0);
                        let new_start = (t - grab_offset_secs).clamp(0.0, max_s);
                        seg.start_secs = new_start;
                        seg.end_secs = (new_start + seg_dur).min(duration_secs);
                        action = TimelineAction::SegmentEdited(idx);
                    }
                }
            }
        }

        if response.clicked() {
            let click_t = x_to_time(pointer_pos.x);
            if pointer_pos.y <= rect.top() + ruler_h + 4.0 {
                state.playhead_secs = click_t;
                action = TimelineAction::Seek(click_t);
            } else if let Some(hit) = segments
                .iter()
                .position(|s| click_t >= s.start_secs && click_t <= s.end_secs)
            {
                state.playhead_secs = click_t;
                action = TimelineAction::Select {
                    idx: hit,
                    seek_secs: click_t,
                };
            } else {
                state.playhead_secs = click_t;
                action = TimelineAction::Seek(click_t);
            }
        }
    }
    if response.drag_stopped() {
        state.drag_mode = None;
    }

    action
}

fn segment_accent(seg: &SongSegment) -> Color32 {
    if !seg.enabled {
        return Palette::TEXT_MUTED;
    }
    match seg.id_status {
        IdStatus::Matched | IdStatus::Manual => Palette::ACCENT_EMERALD,
        IdStatus::LowConfidence => Palette::ACCENT_AMBER,
        IdStatus::Identifying => Palette::ACCENT_CYAN,
        IdStatus::Unidentified => Palette::ACCENT_CORAL,
    }
}

fn choose_tick_step(visible_secs: f64) -> f64 {
    let candidates = [5.0, 10.0, 15.0, 30.0, 60.0, 120.0, 300.0, 600.0, 900.0, 1800.0];
    for c in candidates {
        if visible_secs / c <= 10.0 {
            return c;
        }
    }
    1800.0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn focus_segment_centers_zoomed_window_and_moves_playhead() {
        let mut st = TimelineState {
            zoom: 4.0,
            scroll_ratio: 0.0,
            playhead_secs: 0.0,
            drag_mode: None,
        };
        // 3600s VOD, 4x zoom -> vis_dur = 900s, max_start = 2700s.
        // Song at 1800..2000s (mid 1900s) -> target_vis_start = 1450s -> scroll_ratio ~ 0.537.
        st.focus_segment(1800.0, 2000.0, 3600.0);
        assert!((st.playhead_secs - 1800.0).abs() < 1e-6);
        assert!(
            (st.scroll_ratio - (1450.0 / 2700.0) as f32).abs() < 1e-4,
            "unexpected scroll_ratio {}",
            st.scroll_ratio
        );
    }
}
