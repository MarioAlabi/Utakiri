use crate::theme::Palette;
use crate::types::{IdStatus, SongSegment, format_timestamp, format_timestamp_precise};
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
    song_bound_id: Option<u64>,
    song_vis_start: f64,
    song_vis_dur: f64,
    song_drag_mode: Option<DragMode>,
}

impl Default for TimelineState {
    fn default() -> Self {
        Self {
            zoom: 1.0,
            scroll_ratio: 0.0,
            playhead_secs: 0.0,
            drag_mode: None,
            song_bound_id: None,
            song_vis_start: 0.0,
            song_vis_dur: 60.0,
            song_drag_mode: None,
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
        // Reset precision-timeline view anchor so selecting a song centers it once,
        // without ever shifting again while dragging its start/end edges.
        self.song_bound_id = None;
    }

    fn init_song_window(&mut self, seg: &SongSegment, duration_secs: f64) {
        self.song_bound_id = Some(seg.id);
        let target_dur = (seg.duration_secs() + 30.0).clamp(12.0, duration_secs.max(12.0));
        self.song_vis_dur = target_dur.min(duration_secs.max(2.0));
        let max_s = (duration_secs - self.song_vis_dur).max(0.0);
        self.song_vis_start = (seg.start_secs - 15.0).clamp(0.0, max_s);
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
        return TimelineAction::None;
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
        ui.add(egui::Slider::new(&mut state.zoom, 1.0..=48.0).show_value(false));
        if state.zoom > 1.01 {
            ui.label(egui::RichText::new("Pan").size(12.0).color(Palette::TEXT_MUTED));
            ui.add(egui::Slider::new(&mut state.scroll_ratio, 0.0..=1.0).show_value(false));
        } else {
            state.scroll_ratio = 0.0;
        }
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            ui.label(
                egui::RichText::new("Wheel: Pan · Ctrl/Shift+Wheel: Zoom")
                    .size(10.5)
                    .color(Palette::TEXT_MUTED),
            );
        });
    });

    let avail_w = ui.available_width();
    let height = 140.0_f32;

    let mut vis_dur = duration_secs / state.zoom as f64;
    let max_start = (duration_secs - vis_dur).max(0.0);
    let mut vis_start = max_start * state.scroll_ratio as f64;

    let act = draw_timeline_canvas(
        ui,
        avail_w,
        height,
        peaks,
        duration_secs,
        &mut vis_start,
        &mut vis_dur,
        (duration_secs / 48.0).max(2.0),
        segments,
        selected_idx,
        &mut state.playhead_secs,
        &mut state.drag_mode,
        5.0,
        true,
        false,
    );

    state.zoom = (duration_secs / vis_dur.max(1e-6)).clamp(1.0, 48.0) as f32;
    let new_max_s = (duration_secs - vis_dur).max(0.0);
    state.scroll_ratio = if new_max_s > 1e-6 {
        (vis_start / new_max_s).clamp(0.0, 1.0) as f32
    } else {
        0.0
    };
    act
}

/// Draw a high-precision song trim timeline with a fixed scrollable window that never jumps while dragging.
pub fn draw_song_precision_timeline(
    ui: &mut egui::Ui,
    state: &mut TimelineState,
    peaks: &[(f32, f32)],
    duration_secs: f64,
    segments: &mut [SongSegment],
    selected_idx: Option<usize>,
    empty_hint: &str,
) -> TimelineAction {
    let Some(sel) = selected_idx.filter(|&i| i < segments.len()) else {
        let (rect, _) = ui.allocate_exact_size(
            egui::vec2(ui.available_width(), 96.0),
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
            empty_hint,
            egui::FontId::proportional(13.0),
            Palette::TEXT_MUTED,
        );
        return TimelineAction::None;
    };

    if duration_secs <= 0.0 {
        return TimelineAction::None;
    }

    if state.song_bound_id != Some(segments[sel].id) {
        let seg_clone = segments[sel].clone();
        state.init_song_window(&seg_clone, duration_secs);
    }

    let min_vis_dur = 2.0_f64.min(duration_secs);
    let max_vis_dur = duration_secs.max(min_vis_dur);
    state.song_vis_dur = state.song_vis_dur.clamp(min_vis_dur, max_vis_dur);
    let max_start = (duration_secs - state.song_vis_dur).max(0.0);
    state.song_vis_start = state.song_vis_start.clamp(0.0, max_start);

    ui.horizontal(|ui| {
        ui.label(
            egui::RichText::new(format!("⏱ {}", format_timestamp_precise(state.playhead_secs)))
                .monospace()
                .color(Palette::ACCENT_CYAN),
        );
        ui.separator();
        ui.label(egui::RichText::new("Zoom").size(12.0).color(Palette::TEXT_MUTED));
        let mut song_zoom = (max_vis_dur / state.song_vis_dur).clamp(1.0, (max_vis_dur / min_vis_dur).max(1.0)) as f32;
        let max_zoom = (max_vis_dur / min_vis_dur).max(1.0) as f32;
        if ui.add(egui::Slider::new(&mut song_zoom, 1.0..=max_zoom).logarithmic(true).show_value(false)).changed() {
            let center_t = state.song_vis_start + 0.5 * state.song_vis_dur;
            let new_dur = (max_vis_dur / song_zoom as f64).clamp(min_vis_dur, max_vis_dur);
            let new_max_s = (duration_secs - new_dur).max(0.0);
            state.song_vis_dur = new_dur;
            state.song_vis_start = (center_t - 0.5 * new_dur).clamp(0.0, new_max_s);
        }
        if max_start > 0.01 {
            ui.label(egui::RichText::new("Pan").size(12.0).color(Palette::TEXT_MUTED));
            let mut pan_ratio = (state.song_vis_start / max_start).clamp(0.0, 1.0) as f32;
            if ui.add(egui::Slider::new(&mut pan_ratio, 0.0..=1.0).show_value(false)).changed() {
                state.song_vis_start = pan_ratio as f64 * max_start;
            }
        }
        if ui.small_button("⟲").on_hover_text("Focus selected song").clicked() {
            let seg_clone = segments[sel].clone();
            state.init_song_window(&seg_clone, duration_secs);
        }
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            ui.label(
                egui::RichText::new("Wheel: Pan · Ctrl/Shift+Wheel: Zoom")
                    .size(10.5)
                    .color(Palette::TEXT_MUTED),
            );
        });
    });

    draw_timeline_canvas(
        ui,
        ui.available_width(),
        118.0,
        peaks,
        duration_secs,
        &mut state.song_vis_start,
        &mut state.song_vis_dur,
        min_vis_dur,
        segments,
        Some(sel),
        &mut state.playhead_secs,
        &mut state.song_drag_mode,
        0.5,
        false,
        true,
    )
}

#[allow(clippy::too_many_arguments)]
fn draw_timeline_canvas(
    ui: &mut egui::Ui,
    avail_w: f32,
    height: f32,
    peaks: &[(f32, f32)],
    duration_secs: f64,
    vis_start_ref: &mut f64,
    vis_dur_ref: &mut f64,
    min_vis_dur: f64,
    segments: &mut [SongSegment],
    selected_idx: Option<usize>,
    playhead_secs: &mut f64,
    drag_mode: &mut Option<DragMode>,
    min_seg_secs: f64,
    allow_click_select_other: bool,
    precise_labels: bool,
) -> TimelineAction {
    let mut action = TimelineAction::None;

    let (rect, response) = ui.allocate_exact_size(
        egui::vec2(avail_w, height),
        Sense::click_and_drag(),
    );

    // Handle mouse wheel BEFORE painting so this frame reflects pan/zoom immediately
    if response.hovered() && duration_secs > 0.0 {
        let (scroll, modifiers, zoom_pinch, hover_pos) = ui.input(|i| {
            (
                i.smooth_scroll_delta,
                i.modifiers,
                i.zoom_delta(),
                i.pointer.hover_pos(),
            )
        });
        let wheel = if scroll.y.abs() >= scroll.x.abs() {
            scroll.y
        } else {
            scroll.x
        };
        let is_zoom_mod = modifiers.ctrl || modifiers.shift || modifiers.command;
        let has_pinch = (zoom_pinch - 1.0).abs() > 0.002;

        if (is_zoom_mod && wheel.abs() > 0.5) || has_pinch {
            let factor = if has_pinch {
                zoom_pinch as f64
            } else if wheel > 0.0 {
                1.18
            } else {
                1.0 / 1.18
            };
            let norm = hover_pos
                .map(|p| ((p.x - rect.left()) / rect.width().max(1.0)).clamp(0.0, 1.0) as f64)
                .unwrap_or(0.5);
            let anchor_t = *vis_start_ref + norm * (*vis_dur_ref);
            let new_dur = (*vis_dur_ref / factor).clamp(min_vis_dur.min(duration_secs), duration_secs);
            let max_s = (duration_secs - new_dur).max(0.0);
            *vis_dur_ref = new_dur;
            *vis_start_ref = (anchor_t - norm * new_dur).clamp(0.0, max_s);
            ui.ctx().input_mut(|i| {
                i.smooth_scroll_delta = Vec2::ZERO;
                i.raw_scroll_delta = Vec2::ZERO;
            });
        } else if wheel.abs() > 0.5 {
            let pan_secs = -(wheel as f64 / rect.width().max(1.0) as f64) * (*vis_dur_ref) * 1.4;
            let max_s = (duration_secs - *vis_dur_ref).max(0.0);
            *vis_start_ref = (*vis_start_ref + pan_secs).clamp(0.0, max_s);
            ui.ctx().input_mut(|i| {
                i.smooth_scroll_delta = Vec2::ZERO;
                i.raw_scroll_delta = Vec2::ZERO;
            });
        }
    }

    let vis_start = *vis_start_ref;
    let vis_dur = (*vis_dur_ref).max(1e-6);
    let vis_end = vis_start + vis_dur;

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

    let time_to_x = |t: f64| -> f32 {
        let norm = ((t - vis_start) / vis_dur) as f32;
        rect.left() + norm * rect.width()
    };
    let x_to_time = |x: f32| -> f64 {
        let norm = ((x - rect.left()) / rect.width().max(1.0)).clamp(0.0, 1.0) as f64;
        (vis_start + norm * vis_dur).clamp(0.0, duration_secs)
    };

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
        let tick_lbl = if precise_labels && tick_step < 5.0 {
            format_timestamp_precise(t)
        } else {
            format_timestamp(t)
        };
        painter.text(
            Pos2::new(x + 3.0, rect.top() + 3.0),
            egui::Align2::LEFT_TOP,
            tick_lbl,
            egui::FontId::monospace(10.5),
            Palette::TEXT_MUTED,
        );
        t += tick_step;
    }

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

    if *playhead_secs >= vis_start && *playhead_secs <= vis_end {
        let px = time_to_x(*playhead_secs);
        painter.line_segment(
            [Pos2::new(px, rect.top()), Pos2::new(px, rect.bottom())],
            Stroke::new(1.8_f32, Palette::ACCENT_CYAN),
        );
    }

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
            ui.ctx().set_cursor_icon(if drag_mode.is_some() {
                CursorIcon::Grabbing
            } else {
                CursorIcon::Grab
            });
        }
    }

    if let Some(pointer_pos) = response.interact_pointer_pos() {
        if response.drag_started()
            && let Some(sel) = selected_idx
            && let Some(seg) = segments.get(sel)
            && pointer_pos.y >= wave_rect.top()
        {
            let x1 = time_to_x(seg.start_secs);
            let x2 = time_to_x(seg.end_secs);
            if (pointer_pos.x - x1).abs() <= 10.0 {
                *drag_mode = Some(DragMode::StartEdge(sel));
            } else if (pointer_pos.x - x2).abs() <= 10.0 {
                *drag_mode = Some(DragMode::EndEdge(sel));
            } else if pointer_pos.x > x1 && pointer_pos.x < x2 {
                let grab_t = x_to_time(pointer_pos.x);
                *drag_mode = Some(DragMode::MoveBody {
                    idx: sel,
                    grab_offset_secs: grab_t - seg.start_secs,
                    duration_secs: seg.duration_secs(),
                });
            }
        }

        if response.dragged()
            && let Some(mode) = *drag_mode
        {
            let t = x_to_time(pointer_pos.x);
            match mode {
                DragMode::StartEdge(idx) => {
                    if let Some(seg) = segments.get_mut(idx) {
                        seg.start_secs = t.min(seg.end_secs - min_seg_secs).max(0.0);
                        action = TimelineAction::SegmentEdited(idx);
                    }
                }
                DragMode::EndEdge(idx) => {
                    if let Some(seg) = segments.get_mut(idx) {
                        seg.end_secs = t.max(seg.start_secs + min_seg_secs).min(duration_secs);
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
                *playhead_secs = click_t;
                action = TimelineAction::Seek(click_t);
            } else if allow_click_select_other
                && let Some(hit) = segments
                    .iter()
                    .position(|s| click_t >= s.start_secs && click_t <= s.end_secs)
            {
                *playhead_secs = click_t;
                action = TimelineAction::Select {
                    idx: hit,
                    seek_secs: click_t,
                };
            } else {
                *playhead_secs = click_t;
                action = TimelineAction::Seek(click_t);
            }
        }
    }
    if response.drag_stopped() {
        *drag_mode = None;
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
    let candidates = [
        0.5, 1.0, 2.0, 5.0, 10.0, 15.0, 30.0, 60.0, 120.0, 300.0, 600.0, 900.0, 1800.0,
    ];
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
            ..Default::default()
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
