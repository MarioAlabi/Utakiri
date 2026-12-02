use eframe::egui::{self, Color32, CornerRadius, Margin, Stroke, Visuals};

/// Malabi Dark Studio color palette.
pub struct Palette;

impl Palette {
    pub const BG_BASE: Color32 = Color32::from_rgb(13, 15, 22);
    pub const BG_PANEL: Color32 = Color32::from_rgb(20, 23, 33);
    pub const BG_CARD: Color32 = Color32::from_rgb(27, 31, 44);
    pub const BG_CARD_ALT: Color32 = Color32::from_rgb(33, 38, 54);
    pub const BORDER: Color32 = Color32::from_rgb(48, 55, 76);

    pub const ACCENT_CORAL: Color32 = Color32::from_rgb(255, 92, 124);
    pub const ACCENT_INDIGO: Color32 = Color32::from_rgb(124, 107, 255);
    pub const ACCENT_CYAN: Color32 = Color32::from_rgb(64, 212, 224);
    pub const ACCENT_EMERALD: Color32 = Color32::from_rgb(68, 214, 146);
    pub const ACCENT_AMBER: Color32 = Color32::from_rgb(245, 184, 72);

    pub const TEXT_PRIMARY: Color32 = Color32::from_rgb(238, 241, 248);
    pub const TEXT_MUTED: Color32 = Color32::from_rgb(148, 158, 182);
    pub const WAVEFORM_BAR: Color32 = Color32::from_rgb(86, 102, 138);
    pub const WAVEFORM_ACTIVE: Color32 = Color32::from_rgb(138, 128, 255);
}

/// Apply the custom Malabi Dark Studio theme to the egui context.
pub fn apply_studio_theme(ctx: &egui::Context) {
    let mut visuals = Visuals::dark();
    visuals.panel_fill = Palette::BG_BASE;
    visuals.window_fill = Palette::BG_PANEL;
    visuals.extreme_bg_color = Color32::from_rgb(9, 11, 16);
    visuals.faint_bg_color = Palette::BG_CARD;

    visuals.widgets.noninteractive.bg_fill = Palette::BG_CARD;
    visuals.widgets.noninteractive.weak_bg_fill = Palette::BG_CARD;
    visuals.widgets.noninteractive.bg_stroke = Stroke::new(1.0_f32, Palette::BORDER);
    visuals.widgets.noninteractive.fg_stroke = Stroke::new(1.0_f32, Palette::TEXT_PRIMARY);
    visuals.widgets.noninteractive.corner_radius = CornerRadius::same(8);

    visuals.widgets.inactive.bg_fill = Palette::BG_CARD_ALT;
    visuals.widgets.inactive.weak_bg_fill = Palette::BG_CARD;
    visuals.widgets.inactive.bg_stroke = Stroke::new(1.0_f32, Palette::BORDER);
    visuals.widgets.inactive.fg_stroke = Stroke::new(1.0_f32, Palette::TEXT_PRIMARY);
    visuals.widgets.inactive.corner_radius = CornerRadius::same(8);

    visuals.widgets.hovered.bg_fill = Color32::from_rgb(45, 52, 74);
    visuals.widgets.hovered.bg_stroke = Stroke::new(1.2_f32, Palette::ACCENT_INDIGO);
    visuals.widgets.hovered.fg_stroke = Stroke::new(1.2_f32, Color32::WHITE);
    visuals.widgets.hovered.corner_radius = CornerRadius::same(8);

    visuals.widgets.active.bg_fill = Palette::ACCENT_INDIGO;
    visuals.widgets.active.bg_stroke = Stroke::new(1.2_f32, Palette::ACCENT_CORAL);
    visuals.widgets.active.fg_stroke = Stroke::new(1.5_f32, Color32::WHITE);
    visuals.widgets.active.corner_radius = CornerRadius::same(8);

    visuals.selection.bg_fill = Color32::from_rgba_unmultiplied(124, 107, 255, 85);
    visuals.selection.stroke = Stroke::new(1.2_f32, Palette::ACCENT_INDIGO);
    visuals.window_corner_radius = CornerRadius::same(12);
    visuals.window_stroke = Stroke::new(1.0_f32, Palette::BORDER);

    ctx.set_visuals(visuals);

    let mut style = (*ctx.style()).clone();
    style.spacing.item_spacing = egui::vec2(8.0, 7.0);
    style.spacing.button_padding = egui::vec2(11.0, 6.0);
    style.spacing.window_margin = Margin::same(14);
    ctx.set_style(style);

    install_cjk_fallback_fonts(ctx);
}

/// Register system Japanese/Korean fallback fonts so Whisper transcripts and song titles
/// render cleanly instead of missing-glyph boxes.
fn install_cjk_fallback_fonts(ctx: &egui::Context) {
    let mut candidates = Vec::new();

    #[cfg(target_os = "windows")]
    {
        let win_dir = std::env::var("WINDIR").unwrap_or_else(|_| "C:\\Windows".to_string());
        for rel in [
            "Fonts\\YuGothR.ttc",
            "Fonts\\meiryo.ttc",
            "Fonts\\msgothic.ttc",
            "Fonts\\malgun.ttf",
        ] {
            candidates.push(format!("{win_dir}\\{rel}"));
        }
    }

    #[cfg(not(target_os = "windows"))]
    {
        candidates.extend([
            "/usr/share/fonts/google-noto-sans-cjk-vf-fonts/NotoSansCJK-VF.ttc".to_string(),
            "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc".to_string(),
            "/usr/share/fonts/noto-cjk/NotoSansCJK-Regular.ttc".to_string(),
            "/usr/share/fonts/google-droid-sans-fonts/DroidSansFallbackFull.ttf".to_string(),
            "/run/host/fonts/google-noto-sans-cjk-vf-fonts/NotoSansCJK-VF.ttc".to_string(),
        ]);

        for lang in ["ja", "ko"] {
            if let Ok(out) = std::process::Command::new("fc-match")
                .args(["-f", "%{file}", &format!(":lang={lang}")])
                .output()
                && out.status.success()
            {
                let p = String::from_utf8_lossy(&out.stdout).trim().to_string();
                if !p.is_empty() && !candidates.contains(&p) {
                    candidates.push(p);
                }
            }
        }
    }

    let mut fonts = egui::FontDefinitions::default();
    let mut loaded_any = false;
    for (idx, path) in candidates.iter().enumerate() {
        if let Ok(bytes) = std::fs::read(path) {
            let key = format!("cjk_fallback_{idx}");
            fonts
                .font_data
                .insert(key.clone(), std::sync::Arc::new(egui::FontData::from_owned(bytes)));
            if let Some(fam) = fonts.families.get_mut(&egui::FontFamily::Proportional) {
                fam.push(key.clone());
            }
            if let Some(fam) = fonts.families.get_mut(&egui::FontFamily::Monospace) {
                fam.push(key);
            }
            loaded_any = true;
            // One pan-CJK font (like NotoSansCJK) covers JA + KO; stop after first valid CJK file
            if path.contains("CJK") || path.contains("Fallback") {
                break;
            }
        }
    }
    if loaded_any {
        ctx.set_fonts(fonts);
    }
}

/// Reusable styled card container.
pub fn card_frame() -> egui::Frame {
    egui::Frame::new()
        .fill(Palette::BG_PANEL)
        .stroke(Stroke::new(1.0_f32, Palette::BORDER))
        .corner_radius(CornerRadius::same(10))
        .inner_margin(Margin::same(12))
}

/// Draw a compact colored badge pill.
pub fn badge(ui: &mut egui::Ui, text: &str, color: Color32) {
    let fill = Color32::from_rgba_unmultiplied(color.r(), color.g(), color.b(), 34);
    let stroke = Stroke::new(1.0_f32, Color32::from_rgba_unmultiplied(color.r(), color.g(), color.b(), 140));
    egui::Frame::new()
        .fill(fill)
        .stroke(stroke)
        .corner_radius(CornerRadius::same(12))
        .inner_margin(Margin::symmetric(8, 2))
        .show(ui, |ui| {
            ui.label(egui::RichText::new(text).size(11.0).strong().color(color));
        });
}
