use crate::models::repertoire_path;
use crate::secrets::{SecretKind, get_secret};
use crate::types::{IdStatus, TrackCandidate, WebSearchProvider};
use base64::Engine as _;
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
use std::fs;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock};
use strsim::normalized_levenshtein;

/// Runtime options controlling multi-stage song identification & metadata translation.
#[derive(Debug, Clone)]
pub struct IdentifyOptions<'a> {
    pub use_online: bool,
    /// When `false` (Fast-Pass stage 1), skips heavy Web/Ollama/Gemini rescue.
    pub allow_heavy_rescue: bool,
    pub use_ollama: bool,
    pub ollama_url: &'a str,
    pub ollama_model: &'a str,
    pub web_search_provider: WebSearchProvider,
    pub searxng_url: &'a str,
    pub use_gemini: bool,
    pub gemini_model: &'a str,
    pub audio_wav_bytes: Option<&'a [u8]>,
}

impl<'a> Default for IdentifyOptions<'a> {
    fn default() -> Self {
        Self {
            use_online: true,
            allow_heavy_rescue: true,
            use_ollama: false,
            ollama_url: "http://127.0.0.1:11434",
            ollama_model: "qwen3.5:9b",
            web_search_provider: WebSearchProvider::Builtin,
            searxng_url: "",
            use_gemini: false,
            gemini_model: "gemini-2.5-flash",
            audio_wav_bytes: None,
        }
    }
}

/// Cached entry in local `$XDG_DATA_HOME/utakiri/repertoire.json` for fast offline matching.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RepertoireEntry {
    pub title: String,
    pub artist: String,
    pub lang: String,
    pub lyrics_sample: String,
}

#[derive(Debug, Deserialize)]
struct LrclibTrack {
    #[serde(rename = "trackName")]
    track_name: Option<String>,
    #[serde(rename = "artistName")]
    artist_name: Option<String>,
    #[serde(rename = "albumName")]
    album_name: Option<String>,
    #[serde(rename = "plainLyrics")]
    plain_lyrics: Option<String>,
    #[serde(rename = "syncedLyrics")]
    synced_lyrics: Option<String>,
}

/// Clean Whisper transcript by stripping music markers, timestamps, `*...*` cues, and bracketed tags.
pub fn clean_transcript(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    let mut in_brackets = false;
    let mut in_asterisks = false;
    for ch in raw.chars() {
        match ch {
            '*' => in_asterisks = !in_asterisks,
            '[' | '(' | '（' | '【' => in_brackets = true,
            ']' | ')' | '）' | '】' => in_brackets = false,
            '♪' | '♫' | '♬' | '★' | '☆' => {}
            _ if !in_brackets && !in_asterisks => out.push(ch),
            _ => {}
        }
    }
    out.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// Clean Whisper transcript while preserving `\n` line boundaries between multi-window probes.
pub fn clean_transcript_preserving_lines(raw: &str) -> String {
    raw.lines()
        .map(clean_transcript)
        .filter(|s| !s.is_empty())
        .collect::<Vec<_>>()
        .join("\n")
}

/// True when `cleaned` contains enough real lyrical content (not just `"1 2 3 4"` count-ins).
pub fn has_substantial_lyrics(cleaned: &str) -> bool {
    let meaningful_chars = cleaned.chars().filter(|c| c.is_alphabetic()).count();
    meaningful_chars >= 8 && cleaned.chars().count() >= 12
}

/// Build a Google search URL for manual one-click verification in the user's browser.
pub fn build_browser_search_url(transcript: &str, detected_lang: &str) -> String {
    let cleaned = clean_transcript(transcript);
    let snippet: String = cleaned.chars().take(48).collect();
    let suffix = match detected_lang.to_lowercase().as_str() {
        "ja" => "歌詞",
        "ko" => "가사",
        "es" => "letra",
        _ => "lyrics",
    };
    let q = url_encode(&format!("\"{snippet}\" {suffix}"));
    format!("https://www.google.com/search?q={q}")
}

/// Convenience wrapper for callers using basic boolean flags and local Ollama URL.
#[cfg(test)]
pub fn identify_from_lyrics(
    transcript: &str,
    detected_lang: &str,
    use_online: bool,
    use_ollama: bool,
    ollama_model: &str,
) -> (Vec<TrackCandidate>, IdStatus) {
    let opts = IdentifyOptions {
        use_online,
        use_ollama,
        ollama_model,
        ..IdentifyOptions::default()
    };
    identify_from_lyrics_with_options(transcript, detected_lang, &opts)
}

/// Identify a song from transcribed live vocals using:
/// 1) Local Repertoire cache
/// 2) LRCLIB + Genius (all unverified Genius hits strictly capped `<= 0.49`) + iTunes normalization
/// 3) Optional Level 2 multi-language Web rescue (`Builtin` / `SearXNG` / `Brave` / `Serper`)
/// 4) Optional Ollama (grounded with web snippets) & Gemini final fallback (with objective lyric check)
pub fn identify_from_lyrics_with_options(
    transcript: &str,
    detected_lang: &str,
    opts: &IdentifyOptions<'_>,
) -> (Vec<TrackCandidate>, IdStatus) {
    let cleaned_lines = clean_transcript_preserving_lines(transcript);
    let cleaned = clean_transcript(transcript);
    let has_audio_clip = opts.audio_wav_bytes.is_some_and(|b| !b.is_empty());
    if cleaned.chars().count() < 5 && !(opts.use_gemini && opts.allow_heavy_rescue && has_audio_clip) {
        return (Vec::new(), IdStatus::Unidentified);
    }

    let cjk_frac = cjk_or_hangul_ratio(&cleaned);
    let is_cjk_dominant = cjk_frac >= 0.25
        || ((detected_lang.eq_ignore_ascii_case("ja") || detected_lang.eq_ignore_ascii_case("ko"))
            && count_cjk_or_hangul(&cleaned) >= 6);
    let query_source = if is_cjk_dominant {
        purify_for_cjk_queries(&cleaned)
    } else {
        cleaned.clone()
    };
    let match_basis = if query_source.chars().count() >= 5 {
        &query_source
    } else {
        &cleaned
    };
    let match_with_lines = if is_cjk_dominant {
        cleaned_lines
            .lines()
            .map(purify_for_cjk_queries)
            .filter(|s| !s.is_empty())
            .collect::<Vec<_>>()
            .join("\n")
    } else {
        cleaned_lines.clone()
    };
    let match_multi = if match_with_lines.chars().count() >= 5 {
        &match_with_lines
    } else {
        match_basis
    };

    let mut candidates = if match_basis.chars().count() >= 5 {
        match_local_repertoire(match_multi)
    } else {
        Vec::new()
    };
    let already_strong_local = candidates.first().map(|c| c.score >= 0.85).unwrap_or(false);

    if opts.use_online && !already_strong_local && match_basis.chars().count() >= 5 {
        let use_word_windows = !is_cjk_dominant && !has_cjk_or_hangul(match_basis);
        let queries = build_multi_chunk_queries(match_multi, use_word_windows);
        let found_strong_lrc = AtomicBool::new(false);
        if !queries.is_empty() {
            let lrclib_workers = queries.len().clamp(1, 4);
            let cursor = AtomicUsize::new(0);
            let lrc_results: Mutex<Vec<(usize, Vec<TrackCandidate>)>> = Mutex::new(Vec::new());
            std::thread::scope(|s| {
                for _ in 0..lrclib_workers {
                    s.spawn(|| loop {
                        if found_strong_lrc.load(Ordering::Relaxed) {
                            break;
                        }
                        let qi = cursor.fetch_add(1, Ordering::Relaxed);
                        if qi >= queries.len() {
                            break;
                        }
                        if let Ok(hits) = query_lrclib(&queries[qi], match_multi) {
                            if hits.iter().any(|c| c.score >= 0.85) {
                                found_strong_lrc.store(true, Ordering::Relaxed);
                            }
                            if let Ok(mut guard) = lrc_results.lock() {
                                guard.push((qi, hits));
                            }
                        }
                    });
                }
            });
            if let Ok(mut guard) = lrc_results.into_inner() {
                guard.sort_by_key(|(qi, _)| *qi);
                for (_, mut hits) in guard {
                    candidates.append(&mut hits);
                }
            }
        }

        // Also query Genius lyric search (catches J-Pop / K-Pop / anime / Vocaloid / Latin missing in LRCLIB)
        if !found_strong_lrc.load(Ordering::Relaxed) {
            let g_queries: Vec<&String> = queries.iter().take(6).collect();
            let mut genius_votes: HashMap<(String, String), (usize, TrackCandidate)> =
                HashMap::new();
            let mut seq = 0_usize;
            if !g_queries.is_empty() {
                let g_workers = g_queries.len().clamp(1, 4);
                let g_cursor = AtomicUsize::new(0);
                let g_results: Mutex<Vec<(usize, Vec<TrackCandidate>)>> = Mutex::new(Vec::new());
                std::thread::scope(|s| {
                    for _ in 0..g_workers {
                        s.spawn(|| loop {
                            let qi = g_cursor.fetch_add(1, Ordering::Relaxed);
                            if qi >= g_queries.len() {
                                break;
                            }
                            if let Ok(hits) = query_genius_lyrics(g_queries[qi])
                                && let Ok(mut guard) = g_results.lock()
                            {
                                guard.push((qi, hits));
                            }
                        });
                    }
                });
                if let Ok(mut guard) = g_results.into_inner() {
                    guard.sort_by_key(|(qi, _)| *qi);
                    for (_, hits) in guard {
                        for mut hit in hits {
                            if is_cjk_dominant
                                && !has_cjk_or_hangul(&hit.title)
                                && !has_cjk_or_hangul(&hit.artist)
                            {
                                hit.score *= 0.40;
                            }
                            let key = (hit.title.to_lowercase(), hit.artist.to_lowercase());
                            genius_votes
                                .entry(key)
                                .and_modify(|(_, existing)| {
                                    existing.score = (existing.score + 0.08).min(0.78);
                                })
                                .or_insert_with(|| {
                                    seq += 1;
                                    (seq, hit)
                                });
                        }
                    }
                }
            }

            let mut ranked_genius: Vec<(usize, TrackCandidate)> =
                genius_votes.into_values().collect();
            ranked_genius
                .sort_by(|a, b| b.1.score.total_cmp(&a.1.score).then_with(|| a.0.cmp(&b.0)));
            let mut genius_list: Vec<TrackCandidate> =
                ranked_genius.into_iter().map(|(_, c)| c).collect();

            // Cross-verify top Genius candidates against LRCLIB and cap EVERY unverified
            // Genius candidate <= 0.49 BEFORE sorting so rank #9+ guesses cannot bypass rescue.
            verify_and_cap_genius_candidates(&mut genius_list, match_multi);

            if let Some(top_g) = genius_list.first_mut()
                && let Ok(Some((official_title, official_artist, album))) =
                    query_itunes_normalize(&top_g.title, &top_g.artist, detected_lang, is_cjk_dominant)
            {
                if !needs_title_translation(&official_title)
                    || needs_title_translation(&top_g.title)
                {
                    top_g.title = official_title;
                }
                if !needs_title_translation(&official_artist)
                    || needs_title_translation(&top_g.artist)
                {
                    top_g.artist = official_artist;
                }
                if album.is_some() {
                    top_g.album = album;
                }
                if !top_g.source.contains("iTunes") {
                    top_g.source = format!("{} + iTunes", top_g.source);
                }
                if top_g.source.contains("LRCLIB") {
                    top_g.score = (top_g.score + 0.04).min(0.98);
                }
            }

            candidates.extend(genius_list);
        }
    }

    let mut dedup = deduplicate_candidates(candidates);

    // Stage 2 heavy rescue (skipped on Fast-Pass pass 1 so easy tracks finish in ~1-2s)
    if opts.allow_heavy_rescue {
        let mut web_context_hits: Vec<WebSearchHit> = Vec::new();
        let top_before_web = dedup.first().map(|c| c.score).unwrap_or(0.0);

        if opts.use_online && top_before_web < 0.50 && match_basis.chars().count() >= 5 {
            let (web_cands, raw_hits) = search_web_rescue(
                match_multi,
                detected_lang,
                is_cjk_dominant,
                opts.web_search_provider,
                opts.searxng_url,
            );
            web_context_hits = raw_hits;
            if !web_cands.is_empty() {
                dedup.extend(web_cands);
                dedup = deduplicate_candidates(dedup);
            }
        }

        // Ollama fallback/refiner grounded with web snippets + strict lyric verification
        let top_before_ollama = dedup.first().map(|c| c.score).unwrap_or(0.0);
        if opts.use_ollama && top_before_ollama < 0.50 && match_basis.chars().count() >= 5 {
            if opts.use_online && web_context_hits.is_empty() {
                let focus_hook = build_multi_chunk_queries(
                    match_multi,
                    !is_cjk_dominant && !has_cjk_or_hangul(match_multi),
                )
                .into_iter()
                .next()
                .unwrap_or_else(|| match_basis.to_string());
                let q = build_web_lyric_query(&focus_hook, detected_lang, is_cjk_dominant);
                web_context_hits =
                    search_web_snippets(&q, opts.web_search_provider, opts.searxng_url, is_cjk_dominant);
            }
            if let Ok(Some((llm_title, llm_artist))) = query_ollama_song_guess(
                match_multi,
                detected_lang,
                opts.ollama_url,
                opts.ollama_model,
                &web_context_hits,
            ) {
                let source_tag = format!("Ollama ({})", opts.ollama_model);
                let verified = verify_llm_proposal(
                    &llm_title,
                    &llm_artist,
                    match_multi,
                    detected_lang,
                    is_cjk_dominant,
                    opts.use_online,
                    opts.web_search_provider,
                    opts.searxng_url,
                    &source_tag,
                    &web_context_hits,
                    false,
                );
                dedup.extend(verified);
                dedup = deduplicate_candidates(dedup);
            }
        }

        // Announcement-in-chatter check (e.g. "これを歌いますわ 君とぬいぐるみ" inside win1)
        if dedup.first().map(|c| c.score).unwrap_or(0.0) < 0.50
            && let Some(first_line) = cleaned_lines.lines().next()
            && looks_like_song_announcement(first_line)
        {
            let mut intro_hits = check_spoken_announcement_against_candidates(
                first_line,
                &dedup,
                &web_context_hits,
                detected_lang,
                is_cjk_dominant,
                opts,
            );
            if !intro_hits.is_empty() {
                dedup.append(&mut intro_hits);
                dedup = deduplicate_candidates(dedup);
            }
        }

        // Final fallback: Gemini + Google Search Grounding (and optional short WAV audio clip)
        let top_before_gemini = dedup.first().map(|c| c.score).unwrap_or(0.0);
        if opts.use_gemini
            && top_before_gemini < 0.50
            && let Ok(Some(gem)) = query_gemini_song_guess(
                match_multi,
                detected_lang,
                opts.gemini_model,
                opts.audio_wav_bytes,
            )
        {
            let source_tag = format!("Gemini ({})", opts.gemini_model);
            let verified = verify_llm_proposal(
                &gem.title,
                &gem.artist,
                match_multi,
                detected_lang,
                is_cjk_dominant,
                opts.use_online,
                opts.web_search_provider,
                opts.searxng_url,
                &source_tag,
                &gem.grounding_hits,
                gem.grounded && (has_audio_clip || match_basis.chars().count() < 18),
            );
            dedup.extend(verified);
            dedup = deduplicate_candidates(dedup);
        }
    }

    dedup.truncate(6);
    // Do not promote bare count-ins ("1 2 3 4") or tiny fragments to `Matched` without real lyrics.
    if !has_substantial_lyrics(match_basis) && !opts.use_gemini {
        for c in &mut dedup {
            c.score = c.score.min(0.49);
        }
    }
    let status = match dedup.first().map(|c| c.score) {
        Some(s) if s >= 0.50 => IdStatus::Matched,
        Some(_) => IdStatus::LowConfidence,
        None => IdStatus::Unidentified,
    };

    (dedup, status)
}

/// Cross-verify top Genius candidates against LRCLIB and cap EVERY unverified candidate `<= 0.49`
/// Minimum LRCLIB lyric similarity required to promote a Genius hit.
/// Short snippets (<36 CJK or <48 non-CJK chars) are prone to spoken-chatter false positives,
/// so they require stronger overlap before being accepted.
fn min_genius_lrc_similarity(match_basis: &str) -> f32 {
    let chars = match_basis.chars().count();
    let is_cjk = has_cjk_or_hangul(match_basis);
    if (is_cjk && chars < 36) || (!is_cjk && chars < 48) {
        0.44
    } else {
        0.32
    }
}

/// Verify top Genius candidates against LRCLIB and cap unverified `#9+` hits to `<= 0.49`
/// before sorting, preventing rank `#9+` speculative Genius hits from blocking rescue.
fn verify_and_cap_genius_candidates(genius_list: &mut Vec<TrackCandidate>, match_basis: &str) {
    let min_sim = min_genius_lrc_similarity(match_basis);
    for cand in genius_list.iter_mut().skip(8) {
        cand.score = cand.score.min(0.49);
    }
    let n_check = genius_list.len().min(8);
    if n_check > 0 {
        let cursor = AtomicUsize::new(0);
        let results: Mutex<Vec<(usize, Result<Option<(f32, Option<String>)>, String>)>> =
            Mutex::new(Vec::with_capacity(n_check));
        let workers = n_check.clamp(1, 4);
        std::thread::scope(|s| {
            for _ in 0..workers {
                s.spawn(|| loop {
                    let idx = cursor.fetch_add(1, Ordering::Relaxed);
                    if idx >= n_check {
                        break;
                    }
                    let res = verify_candidate_with_lrclib(
                        &genius_list[idx].title,
                        &genius_list[idx].artist,
                        match_basis,
                    );
                    if let Ok(mut guard) = results.lock() {
                        guard.push((idx, res));
                    }
                });
            }
        });
        if let Ok(guard) = results.into_inner() {
            for (idx, res) in guard {
                let cand = &mut genius_list[idx];
                match res {
                    Ok(Some((lrc_sim, matched_artist))) if lrc_sim >= min_sim => {
                        cand.score = (0.58 + lrc_sim * 0.39).min(0.97);
                        cand.source = "Genius + LRCLIB".to_string();
                        if let Some(art) = matched_artist
                            && !art.is_empty()
                        {
                            cand.artist = art;
                        }
                    }
                    Ok(Some(_)) if match_basis.chars().count() >= 18 => {
                        cand.score = (cand.score * 0.55).min(0.42);
                    }
                    _ => {
                        cand.score = cand.score.min(0.49);
                    }
                }
            }
        }
    }
    genius_list.sort_by(|a, b| b.score.total_cmp(&a.score));
}

/// Fallback: try identifying a song from the streamer's spoken intro right before singing starts.
pub fn identify_from_spoken_intro(
    spoken_intro: &str,
    detected_lang: &str,
    opts: &IdentifyOptions<'_>,
) -> (Vec<TrackCandidate>, IdStatus) {
    let cleaned = clean_transcript(spoken_intro);
    if cleaned.chars().count() < 4 {
        return (Vec::new(), IdStatus::Unidentified);
    }
    let mut candidates = Vec::new();

    if opts.use_ollama
        && let Ok(Some((t, a))) =
            query_ollama_intro_guess(&cleaned, detected_lang, opts.ollama_url, opts.ollama_model)
    {
        if opts.use_online
            && let Ok(Some((it_t, it_a, album))) =
                query_itunes_normalize(&t, &a, detected_lang, false)
        {
            candidates.push(TrackCandidate {
                title: it_t,
                artist: it_a,
                album,
                score: 0.64,
                source: "Intro+Ollama+iTunes".to_string(),
                snippet: cleaned.clone(),
            });
        } else {
            candidates.push(TrackCandidate {
                title: t,
                artist: a,
                album: None,
                score: 0.54,
                source: "Intro+Ollama".to_string(),
                snippet: cleaned.clone(),
            });
        }
    }

    if opts.use_online
        && candidates.is_empty()
        && let Ok(Some((it_t, it_a, album))) =
            query_itunes_normalize(&cleaned, "", detected_lang, false)
    {
        candidates.push(TrackCandidate {
            title: it_t,
            artist: it_a,
            album,
            score: 0.46,
            source: "Intro+iTunes".to_string(),
            snippet: cleaned,
        });
    }

    let status = match candidates.first().map(|c| c.score) {
        Some(s) if s >= 0.50 => IdStatus::Matched,
        Some(_) => IdStatus::LowConfidence,
        None => IdStatus::Unidentified,
    };
    (candidates, status)
}

fn deduplicate_candidates(mut candidates: Vec<TrackCandidate>) -> Vec<TrackCandidate> {
    let mut dedup: Vec<TrackCandidate> = Vec::new();
    candidates.sort_by(|a, b| b.score.total_cmp(&a.score));
    for cand in candidates {
        let exists = dedup.iter().any(|x| {
            x.title.eq_ignore_ascii_case(&cand.title)
                && x.artist.eq_ignore_ascii_case(&cand.artist)
        });
        if !exists {
            dedup.push(cand);
        }
    }
    dedup
}

/// Save a confirmed song into `$XDG_DATA_HOME/utakiri/repertoire.json` for instant future matches.
pub fn save_to_repertoire(title: &str, artist: &str, lang: &str, lyrics: &str) {
    let title = title.trim();
    let lyrics = clean_transcript(lyrics);
    if title.is_empty() || lyrics.chars().count() < 8 {
        return;
    }

    let path = repertoire_path();
    let mut list = load_repertoire();
    if let Some(existing) = list.iter_mut().find(|e| {
        e.title.eq_ignore_ascii_case(title) && e.artist.eq_ignore_ascii_case(artist.trim())
    }) {
        if existing.lyrics_sample.len() < lyrics.len() {
            existing.lyrics_sample = lyrics;
        }
    } else {
        list.push(RepertoireEntry {
            title: title.to_string(),
            artist: artist.trim().to_string(),
            lang: lang.to_string(),
            lyrics_sample: lyrics,
        });
    }

    if let Some(parent) = path.parent() {
        let _ = fs::create_dir_all(parent);
    }
    if let Ok(json) = serde_json::to_string_pretty(&list) {
        let _ = fs::write(&path, json);
    }
}

pub fn load_repertoire() -> Vec<RepertoireEntry> {
    fs::read_to_string(repertoire_path())
        .ok()
        .and_then(|s| serde_json::from_str(&s).ok())
        .unwrap_or_default()
}

fn match_local_repertoire(cleaned_lyrics: &str) -> Vec<TrackCandidate> {
    load_repertoire()
        .into_iter()
        .filter(|entry| !is_editorial_genius_entry(&entry.title, &entry.artist) && !is_cover_or_karaoke_track(&entry.title))
        .filter_map(|entry| {
            let score = lyric_similarity(cleaned_lyrics, &entry.lyrics_sample);
            if score >= 0.35 {
                Some(TrackCandidate {
                    title: entry.title,
                    artist: entry.artist,
                    album: None,
                    score: (score + 0.10).min(0.99),
                    source: "Local Repertoire".to_string(),
                    snippet: entry.lyrics_sample.chars().take(120).collect(),
                })
            } else {
                None
            }
        })
        .collect()
}

/// Build search queries across multiple `\n`-separated windows in round-robin order,
/// prioritizing the middle chorus window (`lines[1]` from `45%` duration) before opening chatter (`lines[0]`).
pub(crate) fn build_multi_chunk_queries(cleaned_with_lines: &str, use_word_windows: bool) -> Vec<String> {
    let lines: Vec<&str> = cleaned_with_lines
        .lines()
        .map(str::trim)
        .filter(|l| l.chars().count() >= 5)
        .collect();
    if lines.len() <= 1 {
        return build_search_queries(cleaned_with_lines, use_word_windows);
    }

    // Order chunks: first chorus window (idx 1), mid chorus window (idx 2), later ad-lib/bridge (idx 3..), then opening (idx 0)
    let mut ordered_lists: Vec<Vec<String>> = Vec::with_capacity(lines.len());
    if lines.len() >= 2 {
        ordered_lists.push(build_search_queries(lines[1], use_word_windows));
    }
    if lines.len() >= 3 {
        ordered_lists.push(build_search_queries(lines[2], use_word_windows));
    }
    for line in lines.iter().skip(3).rev() {
        ordered_lists.push(build_search_queries(line, use_word_windows));
    }
    ordered_lists.push(build_search_queries(lines[0], use_word_windows));

    let max_len = ordered_lists.iter().map(Vec::len).max().unwrap_or(0);
    let mut combined = Vec::new();
    for idx in 0..max_len {
        for list in &ordered_lists {
            if let Some(q) = list.get(idx)
                && !combined.contains(q)
            {
                combined.push(q.clone());
            }
        }
    }
    combined
}

/// Build search queries from a live transcript:
/// - For space-separated languages (ES/EN), extract whole-word windows across intro/middle/chorus
///   without cutting words in half.
/// - For CJK/Hangul without spaces, extract short high-precision character windows.
fn build_search_queries(cleaned: &str, use_word_windows: bool) -> Vec<String> {
    if use_word_windows {
        let words: Vec<String> = cleaned
            .split_whitespace()
            .map(|w| {
                w.trim_matches(|c: char| !c.is_alphanumeric())
                    .to_string()
            })
            .filter(|w| !w.is_empty())
            .collect();

        if words.is_empty() {
            return Vec::new();
        }
        if words.len() <= 6 {
            let full = words.join(" ");
            return if full.chars().count() >= 5 {
                vec![full]
            } else {
                Vec::new()
            };
        }

        let slice_words = |start: usize, count: usize| -> String {
            words
                .iter()
                .skip(start)
                .take(count)
                .cloned()
                .collect::<Vec<_>>()
                .join(" ")
        };

        let len = words.len();
        let mut starts = vec![
            0,
            (len / 5).max(3).min(len.saturating_sub(5)),
            (len * 45 / 100).min(len.saturating_sub(5)),
            (len * 70 / 100).min(len.saturating_sub(5)),
            len.saturating_sub(6),
        ];
        if len >= 14 {
            starts.push(len.saturating_sub(11));
        }

        let mut queries: Vec<String> = starts
            .into_iter()
            .map(|st| {
                let count = if st >= len.saturating_sub(11) { 6 } else { 5 };
                slice_words(st, count)
            })
            .filter(|q| q.chars().count() >= 8)
            .collect();
        queries.dedup();
        return queries;
    }

    // Split whitespace-delimited CJK clauses cleanly first (Whisper separates lyric phrases by spaces)
    // so noisy opening words never poison middle/end chorus hooks and words are never cut in half.
    let clauses: Vec<&str> = cleaned
        .split_whitespace()
        .map(|w| w.trim_matches(|c: char| !c.is_alphanumeric()))
        .filter(|w| w.chars().count() >= 4)
        .collect();
    if clauses.len() >= 2 {
        let mut queries = Vec::new();
        let len = clauses.len();
        if len == 2 {
            let pair01 = format!("{} {}", clauses[0], clauses[1]);
            if pair01.chars().count() <= 30 {
                queries.push(pair01);
            }
        } else {
            // Skip potentially noisy clause 0 first: pair clauses 1+2 when concise
            let pair12 = format!("{} {}", clauses[1], clauses[2]);
            if pair12.chars().count() <= 30 {
                queries.push(pair12);
            } else {
                queries.push(clauses[1].to_string());
            }
        }
        // End chorus phrase (exact last clause if >=8 chars, else last two joined)
        let last = clauses[len - 1];
        if last.chars().count() >= 8 && last.chars().count() <= 26 {
            queries.push(last.to_string());
        } else if len >= 2 {
            let tail = format!("{} {}", clauses[len - 2], last);
            if tail.chars().count() <= 30 {
                queries.push(tail);
            }
        }
        // Center clause(s)
        let mid_idx = len / 2;
        if clauses[mid_idx].chars().count() >= 8 {
            queries.push(clauses[mid_idx].to_string());
        }
        // Remaining intact >=8 char clauses (including opening if needed)
        for cl in &clauses {
            if cl.chars().count() >= 8 && cl.chars().count() <= 28 {
                queries.push((*cl).to_string());
            }
        }
        if len >= 2 {
            let head = format!("{} {}", clauses[0], clauses[1]);
            if head.chars().count() <= 28 {
                queries.push(head);
            }
        }
        queries.retain(|q| q.chars().count() >= 5);
        let mut deduped = Vec::new();
        for q in queries {
            if !deduped.contains(&q) {
                deduped.push(q);
            }
        }
        if !deduped.is_empty() {
            return deduped;
        }
    }

    let chars: Vec<char> = cleaned.chars().collect();
    let mut queries = Vec::new();
    let take_slice = |start: usize, len: usize| -> String {
        chars
            .iter()
            .skip(start)
            .take(len)
            .collect::<String>()
            .trim()
            .to_string()
    };

    if chars.len() <= 16 {
        queries.push(cleaned.to_string());
    } else {
        // Prefer intact ~16-char opening/middle lyric hooks before shorter fragments.
        queries.push(take_slice(0, 16));
        let mid = chars.len() / 2;
        queries.push(take_slice(mid.saturating_sub(6), 15));
        if chars.len() > 45 {
            queries.push(take_slice(chars.len() * 2 / 3, 15));
        }
        if chars.len() > 60 {
            queries.push(take_slice(chars.len().saturating_sub(16), 16));
        }
        queries.push(take_slice(0, 10));
    }
    queries.retain(|q| q.chars().count() >= 5);
    queries.dedup();
    queries
}

/// Fetch LRCLIB lyrics for a candidate `(title, artist)` and return `(similarity, matched_artist)`.
fn verify_candidate_with_lrclib(
    title: &str,
    artist: &str,
    full_transcript: &str,
) -> Result<Option<(f32, Option<String>)>, String> {
    let clean_t = strip_all_parens(title);
    let clean_a = strip_all_parens(artist);
    let queries = [
        format!("{} {}", clean_t, clean_a).trim().to_string(),
        clean_t.clone(),
    ];

    let mut best: Option<(f32, Option<String>)> = None;
    for q in queries {
        if q.is_empty() {
            continue;
        }
        let url = format!("https://lrclib.net/api/search?q={}", url_encode(&q));
        let Ok(mut resp) = http_agent(8)
            .get(&url)
            .header("User-Agent", "Utakiri/0.1 (Malabi)")
            .call()
        else {
            continue;
        };
        let Ok(body) = resp.body_mut().read_to_string() else {
            continue;
        };
        let Ok(tracks) = serde_json::from_str::<Vec<LrclibTrack>>(&body) else {
            continue;
        };
        for tr in tracks.into_iter().take(10) {
            let lyrics_raw = tr
                .plain_lyrics
                .or_else(|| tr.synced_lyrics.map(|s| strip_lrc_timestamps(&s)))
                .unwrap_or_default();
            if lyrics_raw.trim().is_empty() {
                continue;
            }
            let tr_artist = tr.artist_name.unwrap_or_default();
            // If both artists are specified and completely different, prefer matching artist
            let artist_ok = clean_a.is_empty()
                || tr_artist.is_empty()
                || strip_all_parens(&tr_artist).eq_ignore_ascii_case(&clean_a)
                || tr_artist.to_lowercase().contains(&clean_a.to_lowercase())
                || clean_a.to_lowercase().contains(&tr_artist.to_lowercase());
            let mut sim = lyric_similarity(full_transcript, &lyrics_raw);
            if !artist_ok {
                sim *= 0.85;
            }
            let cand_art = if !tr_artist.trim().is_empty() {
                Some(tr_artist.trim().to_string())
            } else {
                None
            };
            if best.as_ref().is_none_or(|(b, _)| sim > *b) {
                best = Some((sim, cand_art));
            }
        }
        if best.as_ref().is_some_and(|(b, _)| *b >= 0.35) {
            break;
        }
    }
    Ok(best)
}

fn is_cjk_or_hangul_char(c: char) -> bool {
    matches!(
        c as u32,
        0x3040..=0x309F // Hiragana
        | 0x30A0..=0x30FF // Katakana
        | 0x4E00..=0x9FFF // CJK Unified Ideographs
        | 0xAC00..=0xD7AF // Hangul Syllables
        | 0x3130..=0x318F // Hangul Compatibility Jamo
    )
}

fn count_cjk_or_hangul(s: &str) -> usize {
    s.chars().filter(|&c| is_cjk_or_hangul_char(c)).count()
}

pub(crate) fn has_cjk_or_hangul(s: &str) -> bool {
    s.chars().any(is_cjk_or_hangul_char)
}

fn cjk_or_hangul_ratio(s: &str) -> f32 {
    let alnum = s.chars().filter(|c| c.is_alphanumeric()).count();
    if alnum == 0 {
        return 0.0;
    }
    count_cjk_or_hangul(s) as f32 / alnum as f32
}

/// Remove ASCII count-ins ("one two three four") and English filler words when
/// Japanese/Korean lyrics dominate so Genius/LRCLIB don't match English songs.
fn purify_for_cjk_queries(cleaned: &str) -> String {
    let kept: Vec<&str> = cleaned
        .split_whitespace()
        .filter(|tok| {
            let has_non_ascii_word = tok.chars().any(is_cjk_or_hangul_char);
            if has_non_ascii_word {
                return true;
            }
            // Drop pure ASCII tokens (like "one", "two", "three", "four", "thank", "you")
            !tok.chars().all(|c| c.is_ascii_alphanumeric() || c.is_ascii_punctuation())
        })
        .collect();

    if kept.is_empty() {
        cleaned.to_string()
    } else {
        kept.join(" ")
    }
}

fn strip_all_parens(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut depth = 0_u32;
    for ch in s.chars() {
        match ch {
            '(' | '[' | '（' | '【' => depth += 1,
            ')' | ']' | '）' | '】' => depth = depth.saturating_sub(1),
            _ if depth == 0 => out.push(ch),
            _ => {}
        }
    }
    out.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn http_agent(timeout_secs: u64) -> ureq::Agent {
    static AGENTS: OnceLock<Mutex<HashMap<u64, ureq::Agent>>> = OnceLock::new();
    let pool = AGENTS.get_or_init(|| Mutex::new(HashMap::new()));
    if let Ok(mut guard) = pool.lock() {
        return guard
            .entry(timeout_secs)
            .or_insert_with(|| {
                ureq::Agent::config_builder()
                    .timeout_global(Some(std::time::Duration::from_secs(timeout_secs)))
                    .build()
                    .into()
            })
            .clone();
    }
    ureq::Agent::config_builder()
        .timeout_global(Some(std::time::Duration::from_secs(timeout_secs)))
        .build()
        .into()
}

pub(crate) fn query_lrclib(query: &str, full_transcript: &str) -> Result<Vec<TrackCandidate>, String> {
    let encoded = url_encode(query);
    let url = format!("https://lrclib.net/api/search?q={encoded}");
    let body = http_agent(10)
        .get(&url)
        .header("User-Agent", "Utakiri/0.1 (Malabi)")
        .call()
        .map_err(|e| format!("LRCLIB request failed: {e}"))?
        .body_mut()
        .read_to_string()
        .map_err(|e| format!("LRCLIB read failed: {e}"))?;

    let tracks: Vec<LrclibTrack> =
        serde_json::from_str(&body).map_err(|e| format!("LRCLIB JSON error: {e}"))?;

    let mut out = Vec::new();
    for tr in tracks {
        let Some(title) = tr.track_name.filter(|s| !s.trim().is_empty()) else {
            continue;
        };
        let artist = tr.artist_name.unwrap_or_default();
        let lyrics_raw = tr
            .plain_lyrics
            .or_else(|| tr.synced_lyrics.map(|s| strip_lrc_timestamps(&s)))
            .unwrap_or_default();
        if lyrics_raw.trim().is_empty() {
            continue;
        }
        let mut score = lyric_similarity(full_transcript, &lyrics_raw);
        if is_cover_or_karaoke_track(&title) {
            score *= 0.88;
        }
        if score >= 0.25 {
            out.push(TrackCandidate {
                title,
                artist,
                album: tr.album_name,
                score,
                source: "LRCLIB".to_string(),
                snippet: lyrics_raw
                    .lines()
                    .take(3)
                    .collect::<Vec<_>>()
                    .join(" / "),
            });
        }
    }
    Ok(out)
}

/// Query Genius public multi-search endpoint (matches inside lyrics across JA/KO/EN/ES).
fn query_genius_lyrics(query: &str) -> Result<Vec<TrackCandidate>, String> {
    let encoded = url_encode(query);
    let url = format!("https://genius.com/api/search/multi?q={encoded}");
    let body = http_agent(10)
        .get(&url)
        .header("User-Agent", "Utakiri/0.1 (Malabi)")
        .call()
        .map_err(|e| format!("Genius request failed: {e}"))?
        .body_mut()
        .read_to_string()
        .map_err(|e| format!("Genius read failed: {e}"))?;

    let root: serde_json::Value =
        serde_json::from_str(&body).map_err(|e| format!("Genius JSON error: {e}"))?;

    let mut out = Vec::new();
    let Some(sections) = root["response"]["sections"].as_array() else {
        return Ok(out);
    };

    for sec in sections {
        let sec_type = sec["type"].as_str().unwrap_or("");
        if sec_type != "lyric" && sec_type != "song" {
            continue;
        }
        let Some(hits) = sec["hits"].as_array() else {
            continue;
        };
        for (rank, hit) in hits.iter().take(4).enumerate() {
            if hit["type"].as_str() != Some("song") {
                continue;
            }
            let res = &hit["result"];
            let Some(raw_title) = res["title"].as_str().filter(|s| !s.trim().is_empty()) else {
                continue;
            };
            let artist = res["primary_artist"]["name"]
                .as_str()
                .unwrap_or("")
                .trim()
                .to_string();
            let title = strip_genius_annotations(raw_title);
            if title.is_empty() || is_editorial_genius_entry(&title, &artist) {
                continue;
            }
            let snippet = hit["highlights"]
                .as_array()
                .and_then(|arr| arr.first())
                .and_then(|h| h["value"].as_str())
                .unwrap_or(query)
                .to_string();

            let base_score = if sec_type == "lyric" { 0.68 } else { 0.56 };
            let mut score = (base_score - rank as f32 * 0.08).max(0.35);
            if is_cover_or_karaoke_track(&title) {
                score *= 0.88;
            }

            out.push(TrackCandidate {
                title,
                artist,
                album: None,
                score,
                source: "Genius".to_string(),
                snippet,
            });
        }
    }
    Ok(out)
}

fn is_editorial_genius_entry(title: &str, artist: &str) -> bool {
    if title.chars().count() > 75 {
        return true;
    }
    let artist_l = artist.to_lowercase();
    if artist_l == "genius"
        || artist_l.starts_with("genius ")
        || artist_l.contains("translations")
        || artist_l.contains("traducciones")
        || artist_l.contains("traduction")
        || artist_l.contains("romanizations")
    {
        return true;
    }
    let title_l = title.to_lowercase();
    for marker in [
        "[インタビュー]",
        "[interview]",
        "[music decipher]",
        "music decipher",
        "全曲読み解き",
        "translator’s note",
        "translator's note",
        "翻訳者の手紙",
        "interview",
        "tracklist",
        "credits",
        "album art",
        "lyrics meaning",
        "について語ります",
        "最新作のリリース",
    ] {
        if title_l.contains(marker) {
            return true;
        }
    }
    false
}

/// Normalize a candidate title & artist using Apple's free iTunes Search API.
fn query_itunes_normalize(
    title: &str,
    artist: &str,
    lang: &str,
    cjk_required: bool,
) -> Result<Option<(String, String, Option<String>)>, String> {
    let term = if artist.trim().is_empty() {
        title.trim().to_string()
    } else {
        format!("{} {}", title.trim(), artist.trim())
    };
    if term.chars().count() < 2 {
        return Ok(None);
    }
    let country = match lang.to_lowercase().as_str() {
        "ja" => "jp",
        "ko" => "kr",
        "es" => "es",
        _ => "us",
    };
    let url = format!(
        "https://itunes.apple.com/search?term={}&entity=song&limit=3&country={country}",
        url_encode(&term)
    );
    let body = http_agent(8)
        .get(&url)
        .header("User-Agent", "Utakiri/0.1 (Malabi)")
        .call()
        .map_err(|e| format!("iTunes request failed: {e}"))?
        .body_mut()
        .read_to_string()
        .map_err(|e| format!("iTunes read failed: {e}"))?;

    let root: serde_json::Value =
        serde_json::from_str(&body).map_err(|e| format!("iTunes JSON error: {e}"))?;
    let Some(results) = root["results"].as_array() else {
        return Ok(None);
    };

    let orig_artist_l = strip_all_parens(artist).to_lowercase();
    for item in results {
        let Some(track) = item["trackName"].as_str().filter(|s| !s.trim().is_empty()) else {
            continue;
        };
        if is_cover_or_karaoke_track(track) {
            continue;
        }
        let it_artist = item["artistName"].as_str().unwrap_or("").trim();
        if is_cover_or_karaoke_track(it_artist) {
            continue;
        }
        if cjk_required && !has_cjk_or_hangul(track) && !has_cjk_or_hangul(it_artist) {
            continue;
        }
        // Only adopt iTunes artist when input artist was empty or matches reasonably
        let final_artist = if orig_artist_l.is_empty()
            || it_artist.to_lowercase().contains(&orig_artist_l)
            || orig_artist_l.contains(&it_artist.to_lowercase())
        {
            if it_artist.is_empty() { artist.trim().to_string() } else { it_artist.to_string() }
        } else {
            artist.trim().to_string()
        };
        let album = item["collectionName"].as_str().map(|s| s.trim().to_string());
        return Ok(Some((track.trim().to_string(), final_artist, album)));
    }
    Ok(None)
}

fn is_cover_or_karaoke_track(text: &str) -> bool {
    let lower = text.to_lowercase();
    for marker in [
        "オルゴール",
        "originally performed by",
        "music box",
        "karaoke",
        "off vocal",
        "instrumental",
        "piano ver",
        "(cover)",
        "[cover]",
        "cover)",
        "cover]",
        "cover by",
        "歌ってみた",
        "remix)",
        "remix]",
        " remix",
        "tribute",
    ] {
        if lower.contains(marker) {
            return true;
        }
    }
    false
}

fn strip_genius_annotations(title: &str) -> String {
    let mut cleaned = title.trim().to_string();
    for noise in [
        "(Romanized)",
        "[Romanized]",
        "(English Translation)",
        "[English Translation]",
        "(Traducción al Español)",
    ] {
        cleaned = cleaned.replace(noise, "");
    }
    cleaned.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// Normalize an HTTP base URL (defaults to `default_url` if empty, trims trailing slashes).
pub fn normalize_base_url(raw: &str, default_url: &str) -> String {
    let trimmed = raw.trim().trim_end_matches('/');
    if trimmed.is_empty() {
        default_url.to_string()
    } else if trimmed.starts_with("http://") || trimmed.starts_with("https://") {
        trimmed.to_string()
    } else {
        format!("http://{trimmed}")
    }
}

/// Fetch available model names from an Ollama server (`/api/tags`), accepting IP, host:port, or URL.
pub fn fetch_ollama_models(base_url: &str) -> Result<(String, Vec<String>), String> {
    let base = normalize_base_url(base_url, "http://127.0.0.1:11434");
    let url = format!("{base}/api/tags");
    let body = http_agent(6)
        .get(&url)
        .call()
        .map_err(|e| format!("Ollama unreachable at {base}: {e}"))?
        .body_mut()
        .read_to_string()
        .map_err(|e| format!("Ollama read error: {e}"))?;

    let root: serde_json::Value =
        serde_json::from_str(&body).map_err(|e| format!("Ollama JSON error: {e}"))?;
    let mut models: Vec<String> = root["models"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|m| m["name"].as_str().map(str::trim).filter(|s| !s.is_empty()))
        .map(String::from)
        .collect();
    models.sort();
    // Put recommended `qwen3.5:9b` at the top if present on the server
    if let Some(pos) = models.iter().position(|m| m == "qwen3.5:9b") {
        let rec = models.remove(pos);
        models.insert(0, rec);
    }
    Ok((base, models))
}

/// Test connectivity to an Ollama instance (`/api/tags`) and check whether `model` is available.
pub fn test_ollama_connection(base_url: &str, model: &str) -> Result<String, String> {
    let (base, models) = fetch_ollama_models(base_url)?;
    let want = model.trim();
    if models.is_empty() {
        return Ok(format!("Connected to {base} (0 models listed)."));
    }
    let has_model = !want.is_empty() && models.iter().any(|m| m == want || m.starts_with(want));
    if has_model {
        Ok(format!("OK ({base}): {want} ready ({} models)", models.len()))
    } else {
        Ok(format!(
            "Connected ({base}, {} models), '{}' not found on server.",
            models.len(),
            want
        ))
    }
}

/// Test connectivity and JSON output on a SearXNG instance (`?format=json`).
pub fn test_searxng_connection(base_url: &str) -> Result<String, String> {
    let base = normalize_base_url(base_url, "");
    if base.is_empty() {
        return Err("Missing SearXNG URL".to_string());
    }
    let hits = query_searxng_json(&base, "yoasobi idol")?;
    Ok(format!("OK ({base}): {} JSON results", hits.len()))
}

fn query_ollama_song_guess(
    lyrics: &str,
    lang: &str,
    ollama_url: &str,
    model: &str,
    web_hits: &[WebSearchHit],
) -> Result<Option<(String, String)>, String> {
    let web_ctx = if web_hits.is_empty() {
        String::new()
    } else {
        let lines: Vec<String> = web_hits
            .iter()
            .take(5)
            .enumerate()
            .map(|(i, h)| {
                let snip: String = h.snippet.chars().take(180).collect();
                format!("{}. [{}] {} ({}) — {}", i + 1, h.engine, h.title, h.url, snip)
            })
            .collect();
        format!("\n\nWeb search results:\n{}", lines.join("\n"))
    };

    let prompt = format!(
        "These lyrics were transcribed from a live singing or cover stream (detected language: {lang}, small phonetic errors or Spanish/English cover lyrics may appear). Identify the canonical original song title and artist using the lyrics and web search evidence. If unsure or no match fits, reply empty strings. Reply strictly as JSON: {{\"title\":\"...\",\"artist\":\"...\"}}\n\nLyrics:\n{lyrics}{web_ctx}"
    );
    run_ollama_json(&prompt, ollama_url, model)
}

fn query_ollama_intro_guess(
    spoken: &str,
    lang: &str,
    ollama_url: &str,
    model: &str,
) -> Result<Option<(String, String)>, String> {
    let prompt = format!(
        "A streamer spoke right before starting a song (language: {lang}). Extract the song title and artist if she announced it; otherwise reply empty strings. Strictly JSON: {{\"title\":\"...\",\"artist\":\"...\"}}\n\nSpeech:\n{spoken}"
    );
    run_ollama_json(&prompt, ollama_url, model)
}

fn run_ollama_json(
    prompt: &str,
    ollama_url: &str,
    model: &str,
) -> Result<Option<(String, String)>, String> {
    let base = normalize_base_url(ollama_url, "http://127.0.0.1:11434");
    let endpoint = format!("{base}/api/generate");
    // Disable thinking tokens by default so reasoning models (e.g. qwen3.5) respond in <1s
    // instead of spending >45s in internal monologues; fall back cleanly if an older server rejects `think`.
    let payload_no_think = serde_json::json!({
        "model": model,
        "prompt": prompt,
        "stream": false,
        "think": false,
        "format": "json"
    });
    let payload_compat = serde_json::json!({
        "model": model,
        "prompt": prompt,
        "stream": false,
        "format": "json"
    });

    let mut response = match http_agent(60).post(&endpoint).send_json(&payload_no_think) {
        Ok(resp) => resp,
        Err(_) => http_agent(60)
            .post(&endpoint)
            .send_json(&payload_compat)
            .map_err(|e| format!("Ollama unreachable ({base}): {e}"))?,
    };

    let body = response
        .body_mut()
        .read_to_string()
        .map_err(|e| format!("Ollama read error: {e}"))?;

    let root: serde_json::Value =
        serde_json::from_str(&body).map_err(|e| format!("Ollama JSON error: {e}"))?;
    let resp_text = root["response"]
        .as_str()
        .filter(|s| !s.trim().is_empty())
        .or_else(|| root["thinking"].as_str())
        .unwrap_or("");
    Ok(parse_llm_title_artist_json(resp_text))
}

#[derive(Debug, Clone)]
struct GeminiGuess {
    title: String,
    artist: String,
    grounded: bool,
    grounding_hits: Vec<WebSearchHit>,
}

fn query_gemini_song_guess(
    lyrics: &str,
    lang: &str,
    model: &str,
    audio_wav_bytes: Option<&[u8]>,
) -> Result<Option<GeminiGuess>, String> {
    let Some(api_key) = get_secret(SecretKind::GeminiApiKey) else {
        return Ok(None);
    };
    let clean_model = if model.trim().is_empty() {
        "gemini-2.5-flash"
    } else {
        model.trim()
    };
    let endpoint = format!(
        "https://generativelanguage.googleapis.com/v1beta/models/{clean_model}:generateContent?key={}",
        url_encode(&api_key)
    );

    let prompt = format!(
        "Identify the exact song sung in this live stream clip (detected language hint: {lang}). Use Google Search grounding to verify the exact title and original artist (even for Spanish covers of anime/Vocaloid/J-Pop/K-Pop songs). Reply strictly as JSON: {{\"title\":\"...\",\"artist\":\"...\"}}. If you cannot identify it confidently, return empty strings.\n\nTranscribed lyrics:\n{lyrics}"
    );
    let mut parts = vec![serde_json::json!({ "text": prompt })];
    if let Some(wav) = audio_wav_bytes
        && !wav.is_empty()
    {
        let b64 = base64::engine::general_purpose::STANDARD.encode(wav);
        parts.push(serde_json::json!({
            "inline_data": {
                "mime_type": "audio/wav",
                "data": b64
            }
        }));
    }

    let payload = serde_json::json!({
        "contents": [{ "parts": parts }],
        "tools": [{ "google_search": {} }],
        "generationConfig": { "temperature": 0.1 }
    });

    let body = http_agent(45)
        .post(&endpoint)
        .send_json(&payload)
        .map_err(|e| format!("Gemini request failed: {e}"))?
        .body_mut()
        .read_to_string()
        .map_err(|e| format!("Gemini read failed: {e}"))?;

    let root: serde_json::Value =
        serde_json::from_str(&body).map_err(|e| format!("Gemini JSON error: {e}"))?;

    let cand0 = &root["candidates"][0];
    let text = cand0["content"]["parts"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|p| p["text"].as_str())
        .collect::<Vec<_>>()
        .join("\n");

    let Some((title, artist)) = parse_llm_title_artist_json(&text) else {
        return Ok(None);
    };

    let grounding_hits: Vec<WebSearchHit> = cand0["groundingMetadata"]["groundingChunks"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|ch| {
            let web = &ch["web"];
            let url = web["uri"].as_str()?.trim().to_string();
            let hit_title = web["title"].as_str().unwrap_or("").trim().to_string();
            if url.is_empty() {
                return None;
            }
            Some(WebSearchHit {
                title: hit_title,
                url,
                snippet: String::new(),
                engine: "google_search".to_string(),
            })
        })
        .collect();

    Ok(Some(GeminiGuess {
        title,
        artist,
        grounded: !grounding_hits.is_empty(),
        grounding_hits,
    }))
}

fn parse_llm_title_artist_json(raw: &str) -> Option<(String, String)> {
    let trimmed = raw.trim();
    if let Ok(parsed) = serde_json::from_str::<serde_json::Value>(trimmed)
        && let Some(pair) = extract_title_artist_fields(&parsed)
    {
        return Some(pair);
    }

    // Recover `{...}` block when model wraps JSON inside markdown fences or preamble.
    let mut start_opt = trimmed.find('{');
    while let Some(start) = start_opt {
        if let Some(rel_end) = trimmed[start..].rfind('}') {
            let slice = &trimmed[start..=start + rel_end];
            if let Ok(parsed) = serde_json::from_str::<serde_json::Value>(slice)
                && let Some(pair) = extract_title_artist_fields(&parsed)
            {
                return Some(pair);
            }
        }
        start_opt = trimmed[start + 1..].find('{').map(|o| start + 1 + o);
    }
    None
}

fn extract_title_artist_fields(parsed: &serde_json::Value) -> Option<(String, String)> {
    let title = parsed["title"].as_str()?.trim();
    if title.is_empty() || title.eq_ignore_ascii_case("unknown") || title.eq_ignore_ascii_case("none") {
        return None;
    }
    let artist = parsed["artist"].as_str().unwrap_or("").trim();
    Some((title.to_string(), artist.to_string()))
}

/// Detect whether a title/artist string has CJK/Hangul text without already containing
/// a Latin translation/romanization (at least 3 ASCII letters alongside it).
pub(crate) fn needs_title_translation(text: &str) -> bool {
    if !has_cjk_or_hangul(text) {
        return false;
    }
    let ascii_letters = text.chars().filter(|c| c.is_ascii_alphabetic()).count();
    ascii_letters < 3
}

fn cjk_source_lang(text: &str, hint: &str) -> &'static str {
    let has_hangul = text
        .chars()
        .any(|c| matches!(c as u32, 0xAC00..=0xD7AF | 0x3130..=0x318F));
    if has_hangul {
        "ko"
    } else if hint.eq_ignore_ascii_case("ko") {
        "ko"
    } else {
        "ja"
    }
}

fn translate_text_mymemory(text: &str, src_lang: &str, dst_lang: &str) -> Option<String> {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return None;
    }
    let url = format!(
        "https://api.mymemory.translated.net/get?q={}&langpair={src_lang}|{dst_lang}",
        url_encode(trimmed)
    );
    let body = http_agent(6)
        .get(&url)
        .header("User-Agent", "Utakiri/0.1 (Malabi)")
        .call()
        .ok()?
        .body_mut()
        .read_to_string()
        .ok()?;
    let root: serde_json::Value = serde_json::from_str(&body).ok()?;
    if root["responseStatus"].as_i64() != Some(200) {
        return None;
    }
    let translated = root["responseData"]["translatedText"]
        .as_str()?
        .trim()
        .trim_matches('"')
        .trim()
        .to_string();
    if translated.is_empty()
        || translated.eq_ignore_ascii_case(trimmed)
        || translated.to_uppercase().contains("MYMEMORY WARNING")
    {
        return None;
    }
    Some(translated)
}

/// Reorder `"日本語 (English Title)"` -> `Some(("English Title", "日本語"))` when Genius
/// already includes an English/romaji title inside parentheses.
fn extract_latin_parens_pair(s: &str) -> Option<(String, String)> {
    let trimmed = s.trim();
    let open = trimmed.rfind('(')?;
    let close = trimmed.rfind(')')?;
    if close <= open + 2 {
        return None;
    }
    let inside = trimmed[open + 1..close].trim();
    let outside = format!("{}{}", &trimmed[..open], &trimmed[close + 1..])
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ");
    let inside_ascii = inside.chars().filter(|c| c.is_ascii_alphabetic()).count();
    let inside_low = inside.to_lowercase();
    let is_qualifier = inside_low.starts_with("feat")
        || inside_low.starts_with("ft.")
        || inside_low.starts_with("with ")
        || inside_low.contains("cover")
        || inside_low.contains("remix")
        || inside_low.contains("acoustic")
        || inside_low.contains("live")
        || inside_low.ends_with("ver.")
        || inside_low.ends_with("version");
    if !is_qualifier && inside_ascii >= 3 && !has_cjk_or_hangul(inside) && has_cjk_or_hangul(&outside) {
        Some((inside.to_string(), outside))
    } else {
        None
    }
}

fn format_english_preferred_title(raw: &str) -> String {
    if let Some((latin, cjk)) = extract_latin_parens_pair(raw) {
        format!("{latin} ({cjk})")
    } else {
        raw.trim().to_string()
    }
}

fn format_english_preferred_artist(raw: &str) -> String {
    if let Some((latin, _)) = extract_latin_parens_pair(raw) {
        latin
    } else {
        raw.trim().to_string()
    }
}

fn artists_compatible(expected: &str, candidate: &str) -> bool {
    let e = strip_all_parens(expected).to_lowercase();
    let c = strip_all_parens(candidate).to_lowercase();
    if e.is_empty() || c.is_empty() {
        return true;
    }
    if e.contains(&c) || c.contains(&e) {
        return true;
    }
    // Compare Latin portions if both have parenthesized romanizations, e.g. `なとり (natori)`
    if let (Some((el, _)), Some((cl, _))) =
        (extract_latin_parens_pair(expected), extract_latin_parens_pair(candidate))
    {
        let ell = el.to_lowercase();
        let cll = cl.to_lowercase();
        if ell.contains(&cll) || cll.contains(&ell) {
            return true;
        }
    }
    false
}

/// Look up international/English title & romanized artist from Genius search hits.
fn query_genius_english_meta(title: &str, artist: &str) -> Option<(Option<String>, Option<String>)> {
    let clean_t = strip_all_parens(title);
    let clean_a = strip_all_parens(artist);
    let q = if clean_a.is_empty() {
        clean_t.clone()
    } else {
        format!("{clean_t} {clean_a}")
    };
    if q.chars().count() < 2 {
        return None;
    }
    let url = format!("https://genius.com/api/search/multi?q={}", url_encode(&q));
    let body = http_agent(6)
        .get(&url)
        .header("User-Agent", "Utakiri/0.1 (Malabi)")
        .call()
        .ok()?
        .body_mut()
        .read_to_string()
        .ok()?;
    let root: serde_json::Value = serde_json::from_str(&body).ok()?;
    let sections = root["response"]["sections"].as_array()?;

    for sec in sections {
        let st = sec["type"].as_str().unwrap_or("");
        if st != "song" && st != "lyric" {
            continue;
        }
        let Some(hits) = sec["hits"].as_array() else {
            continue;
        };
        for hit in hits.iter().take(5) {
            if hit["type"].as_str() != Some("song") {
                continue;
            }
            let res = &hit["result"];
            let raw_title = strip_genius_annotations(res["title"].as_str().unwrap_or(""));
            let raw_artist = res["primary_artist"]["name"].as_str().unwrap_or("").trim();
            if raw_title.is_empty() || is_editorial_genius_entry(&raw_title, raw_artist) {
                continue;
            }
            if !artists_compatible(artist, raw_artist) && !clean_t.is_empty() && !raw_title.contains(&clean_t) {
                continue;
            }
            let title_opt = extract_latin_parens_pair(&raw_title)
                .map(|(latin, cjk)| format!("{latin} ({cjk})"))
                .or_else(|| {
                    (!needs_title_translation(&raw_title) && raw_title.chars().any(|c| c.is_ascii_alphabetic()))
                        .then(|| format!("{raw_title} ({clean_t})"))
                });
            let artist_opt = if !raw_artist.is_empty() && !needs_title_translation(raw_artist) {
                Some(format_english_preferred_artist(raw_artist))
            } else {
                None
            };
            if title_opt.is_some() || artist_opt.is_some() {
                return Some((title_opt, artist_opt));
            }
        }
    }
    None
}

#[derive(Debug, Clone)]
struct WebSearchHit {
    title: String,
    url: String,
    snippet: String,
    engine: String,
}

fn build_web_lyric_query(match_basis: &str, detected_lang: &str, is_cjk: bool) -> String {
    let hook: String = if is_cjk {
        match_basis.chars().take(26).collect()
    } else {
        match_basis.split_whitespace().take(9).collect::<Vec<_>>().join(" ")
    };
    let lang_l = detected_lang.to_lowercase();
    if lang_l == "ko" {
        format!("{hook} 가사")
    } else if is_cjk || lang_l == "ja" {
        format!("{hook} 歌詞")
    } else if lang_l == "es" {
        format!("{hook} letra")
    } else {
        format!("{hook} lyrics")
    }
}

fn looks_like_song_announcement(line: &str) -> bool {
    let low = line.to_lowercase();
    [
        "歌います",
        "歌おう",
        "を歌う",
        "歌って",
        "曲は",
        "これ歌",
        "voy a cantar",
        "next song",
        "sing ",
    ]
    .iter()
    .any(|kw| low.contains(kw))
}

/// Verify if a spoken announcement line literally named one of our top Web/Ollama candidates
/// (e.g. `"これを歌いますわ 君とぬいぐるみ"` -> `君とぬいぐるみ - コレサワ`), confirmed by online catalog/lyrics.
fn check_spoken_announcement_against_candidates(
    spoken_line: &str,
    existing_cands: &[TrackCandidate],
    web_hits: &[WebSearchHit],
    detected_lang: &str,
    is_cjk_dominant: bool,
    opts: &IdentifyOptions<'_>,
) -> Vec<TrackCandidate> {
    let mut out = Vec::new();
    let spoken_norm = normalize_for_match(spoken_line);
    if spoken_norm.chars().count() < 6 {
        return out;
    }

    let mut pairs: Vec<(String, String, Option<&WebSearchHit>)> = existing_cands
        .iter()
        .map(|c| (strip_all_parens(&c.title), strip_all_parens(&c.artist), None))
        .collect();
    for h in web_hits {
        if let Some((t, a)) = clean_web_result_to_song(&h.title) {
            pairs.push((strip_all_parens(&t), strip_all_parens(&a), Some(h)));
        }
    }
    if opts.use_ollama
        && let Ok(Some((t, a))) =
            query_ollama_intro_guess(spoken_line, detected_lang, opts.ollama_url, opts.ollama_model)
    {
        pairs.push((strip_all_parens(&t), strip_all_parens(&a), None));
    }

    for (title, artist, hit_opt) in pairs {
        let t_norm = normalize_for_match(&title);
        if t_norm.chars().count() < 4 || !spoken_norm.contains(&t_norm) {
            continue;
        }
        // Require corroboration from web hit or iTunes/LRCLIB before promoting announcement,
        // and use iTunes normalization to populate missing artist/album metadata.
        let itunes_match = if opts.use_online {
            query_itunes_normalize(&title, &artist, detected_lang, is_cjk_dominant)
                .ok()
                .flatten()
        } else {
            None
        };
        if hit_opt.is_some() || itunes_match.is_some() {
            let (final_title, final_artist, album) = if let Some((it_t, it_a, it_alb)) = itunes_match
            {
                let norm_it = normalize_for_match(&it_t);
                let title_matches = !norm_it.is_empty()
                    && (norm_it == t_norm
                        || norm_it.contains(&t_norm)
                        || t_norm.contains(&norm_it)
                        || spoken_norm.contains(&norm_it));
                if !title_matches {
                    continue;
                }
                (it_t, if it_a.is_empty() { artist } else { it_a }, it_alb)
            } else if has_cjk_or_hangul(&artist) && artist.chars().count() > 24 {
                // Reject noisy sentence fragments mistakenly split as an artist name
                continue;
            } else {
                (title, artist, None)
            };
            out.push(TrackCandidate {
                title: final_title,
                artist: final_artist,
                album,
                score: 0.68,
                source: "Intro+Announcement+Verified".to_string(),
                snippet: spoken_line.chars().take(120).collect(),
            });
            break;
        }
    }
    out
}

/// Level 2 web rescue across JA / KO / ES / EN (including covers):
/// queries active search backend (Builtin Yahoo JP + YouTube, or SearXNG / Brave / Serper)
/// and verifies extracted song titles via VocaDB / UtaiteDB / LRCLIB / fetched lyric pages.
fn search_web_rescue(
    match_basis: &str,
    detected_lang: &str,
    is_cjk_dominant: bool,
    provider: WebSearchProvider,
    searxng_url: &str,
) -> (Vec<TrackCandidate>, Vec<WebSearchHit>) {
    let hooks =
        build_multi_chunk_queries(match_basis, !is_cjk_dominant && !has_cjk_or_hangul(match_basis));
    let mut seen_titles: Vec<String> = Vec::new();
    let mut seen_urls: HashSet<String> = HashSet::new();
    let mut raw_hits: Vec<WebSearchHit> = Vec::new();
    let mut out = Vec::new();

    let mut search_queries: Vec<String> = hooks
        .iter()
        .take(8)
        .map(|h| build_web_lyric_query(h, detected_lang, is_cjk_dominant))
        .collect();
    // If lyric-suffixed queries don't match, try up to 8 clean raw exact phrases without "歌詞"
    // so blog/cover/YouTube hits (e.g. `稲葉浩志「マイミライ」`) are still discovered.
    if is_cjk_dominant {
        for raw_hook in hooks.iter().filter(|h| h.chars().count() >= 9).take(8) {
            if !search_queries.contains(raw_hook) {
                search_queries.push(raw_hook.clone());
            }
        }
    }

    for q in search_queries {
        let hits = search_web_snippets(&q, provider, searxng_url, is_cjk_dominant);
        if hits.is_empty() {
            continue;
        }
        for h in &hits {
            if !raw_hits.iter().any(|x| x.url == h.url) && raw_hits.len() < 10 {
                raw_hits.push(h.clone());
            }
        }

        let mut batch: Vec<(String, String, bool, &WebSearchHit)> = Vec::new();
        for h in hits.iter().take(10) {
            let (title, hint_artist) = clean_web_result_to_song(&h.title)
                .unwrap_or_else(|| (h.title.trim().to_string(), String::new()));
            if title.is_empty() {
                continue;
            }
            let dedup_key = format!("{}|{}", title.to_lowercase(), h.url);
            if !seen_urls.insert(dedup_key) {
                continue;
            }
            let title_seen = seen_titles.iter().any(|t| t.eq_ignore_ascii_case(&title));
            if !title_seen {
                seen_titles.push(title.clone());
            }
            batch.push((title, hint_artist, title_seen, h));
        }

        if !batch.is_empty() {
            let workers = batch.len().clamp(1, 4);
            let cursor = AtomicUsize::new(0);
            let found_match = AtomicBool::new(false);
            let results: Mutex<Vec<(usize, Vec<TrackCandidate>)>> =
                Mutex::new(Vec::with_capacity(batch.len()));
            std::thread::scope(|s| {
                for _ in 0..workers {
                    s.spawn(|| loop {
                        if found_match.load(Ordering::Relaxed) {
                            break;
                        }
                        let idx = cursor.fetch_add(1, Ordering::Relaxed);
                        if idx >= batch.len() {
                            break;
                        }
                        let (ref title, ref hint_artist, _, h) = batch[idx];
                        let verified = verify_candidate_across_sources(
                            title,
                            hint_artist,
                            match_basis,
                            is_cjk_dominant,
                            Some(h),
                            provider_source_label(provider),
                        );
                        if verified.iter().any(|c| c.score >= 0.55) {
                            found_match.store(true, Ordering::Relaxed);
                        }
                        if let Ok(mut guard) = results.lock() {
                            guard.push((idx, verified));
                        }
                    });
                }
            });
            if let Ok(mut guard) = results.into_inner() {
                guard.sort_by_key(|(idx, _)| *idx);
                for (idx, verified) in guard {
                    let has_match = verified.iter().any(|c| c.score >= 0.55);
                    out.extend(verified);
                    let (ref title, ref hint_artist, title_seen, h) = batch[idx];
                    if !has_match
                        && !title_seen
                        && out.len() < 4
                        && clean_web_result_to_song(&h.title).is_some()
                    {
                        out.push(TrackCandidate {
                            title: title.clone(),
                            artist: hint_artist.clone(),
                            album: None,
                            score: 0.44,
                            source: format!("{} (Web)", provider_source_label(provider)),
                            snippet: if h.snippet.is_empty() {
                                match_basis.chars().take(120).collect()
                            } else {
                                h.snippet.chars().take(120).collect()
                            },
                        });
                    }
                    if has_match {
                        return (out, raw_hits);
                    }
                }
            }
        }
    }
    (out, raw_hits)
}

fn provider_source_label(provider: WebSearchProvider) -> &'static str {
    match provider {
        WebSearchProvider::Builtin => "Yahoo JP + YouTube",
        WebSearchProvider::Searxng => "SearXNG",
        WebSearchProvider::Brave => "Brave",
        WebSearchProvider::Serper => "Serper",
    }
}

fn search_web_snippets(
    query: &str,
    provider: WebSearchProvider,
    searxng_url: &str,
    prefer_yahoo_jp: bool,
) -> Vec<WebSearchHit> {
    match provider {
        WebSearchProvider::Searxng if !searxng_url.trim().is_empty() => {
            if let Ok(hits) = query_searxng_json(searxng_url, query)
                && !hits.is_empty()
            {
                return hits;
            }
        }
        WebSearchProvider::Brave => {
            if let Some(key) = get_secret(SecretKind::BraveApiKey)
                && let Ok(hits) = query_brave_json(&key, query)
                && !hits.is_empty()
            {
                return hits;
            }
        }
        WebSearchProvider::Serper => {
            if let Some(key) = get_secret(SecretKind::SerperApiKey)
                && let Ok(hits) = query_serper_json(&key, query)
                && !hits.is_empty()
            {
                return hits;
            }
        }
        _ => {}
    }

    // Built-in fallback (and automatic fallback if SearXNG/API fails or key absent)
    let mut combined = Vec::new();
    if prefer_yahoo_jp && let Ok(mut yhits) = query_yahoo_jp_hits(query) {
        combined.append(&mut yhits);
    }
    if let Ok(mut ythits) = query_youtube_search_hits(query) {
        combined.append(&mut ythits);
    }
    if !prefer_yahoo_jp
        && combined.len() < 3
        && let Ok(mut yhits) = query_yahoo_jp_hits(query)
    {
        combined.append(&mut yhits);
    }
    combined
}

/// Objectively verify an LLM (Ollama / Gemini) `(title, artist)` proposal against real lyrics
/// from LRCLIB, VocaDB/UtaiteDB, and matching lyric webpages (`>= 0.30` required for `Matched`).
fn verify_llm_proposal(
    title: &str,
    artist: &str,
    match_basis: &str,
    detected_lang: &str,
    is_cjk_dominant: bool,
    use_online: bool,
    provider: WebSearchProvider,
    searxng_url: &str,
    source_tag: &str,
    web_hits: &[WebSearchHit],
    allow_grounded_audio_match: bool,
) -> Vec<TrackCandidate> {
    let mut out = Vec::new();
    let t_low = strip_all_parens(title).to_lowercase();
    let mut candidate_hits: Vec<WebSearchHit> = web_hits
        .iter()
        .filter(|h| !t_low.is_empty() && h.title.to_lowercase().contains(&t_low))
        .cloned()
        .collect();
    if candidate_hits.is_empty()
        && let Some(first) = web_hits.first()
    {
        candidate_hits.push(first.clone());
    }

    if use_online {
        out = verify_candidate_across_sources(
            title,
            artist,
            match_basis,
            is_cjk_dominant,
            candidate_hits.first(),
            source_tag,
        );

        // If LRCLIB/VocaDB didn't have the song (common for indie/J-Pop/TuneCore),
        // actively search `{title} {artist} 歌詞/lyrics` to fetch & verify its official lyrics page!
        if !out.iter().any(|c| c.score >= 0.50) {
            let suffix = if is_cjk_dominant || detected_lang.eq_ignore_ascii_case("ja") {
                "歌詞"
            } else if detected_lang.eq_ignore_ascii_case("es") {
                "letra"
            } else {
                "lyrics"
            };
            let lookup_q = format!(
                "{} {} {suffix}",
                strip_all_parens(title),
                strip_all_parens(artist)
            );
            let targeted_hits =
                search_web_snippets(lookup_q.trim(), provider, searxng_url, is_cjk_dominant);
            for th in targeted_hits.iter().filter(|h| is_lyric_or_music_url(&h.url)).take(2) {
                let mut verified = verify_candidate_across_sources(
                    title,
                    artist,
                    match_basis,
                    is_cjk_dominant,
                    Some(th),
                    source_tag,
                );
                let ok = verified.iter().any(|c| c.score >= 0.50);
                out.append(&mut verified);
                if ok {
                    break;
                }
            }
        }
    }

    let has_verified_match = out.iter().any(|c| c.score >= 0.50);
    if !has_verified_match {
        // Only promote without full text verification when audio+Search grounding ran for short/silent clips.
        let unverified_score = if allow_grounded_audio_match { 0.72 } else { 0.42 };
        let status_note = if allow_grounded_audio_match {
            "Audio + Google Search"
        } else {
            "unverified"
        };
        if use_online
            && let Ok(Some((it_title, it_artist, album))) =
                query_itunes_normalize(title, artist, detected_lang, is_cjk_dominant)
        {
            out.push(TrackCandidate {
                title: it_title,
                artist: it_artist,
                album,
                score: unverified_score,
                source: format!("{source_tag}+iTunes ({status_note})"),
                snippet: match_basis.chars().take(120).collect(),
            });
        } else {
            out.push(TrackCandidate {
                title: title.to_string(),
                artist: artist.to_string(),
                album: None,
                score: if allow_grounded_audio_match { 0.68 } else { 0.35 },
                source: format!("{source_tag} ({status_note})"),
                snippet: match_basis.chars().take(120).collect(),
            });
        }
    }
    out
}

fn verify_candidate_across_sources(
    title: &str,
    artist: &str,
    match_basis: &str,
    is_cjk_dominant: bool,
    web_hit: Option<&WebSearchHit>,
    source_tag: &str,
) -> Vec<TrackCandidate> {
    let mut out = Vec::new();
    let q = if artist.trim().is_empty() {
        strip_all_parens(title)
    } else {
        format!("{} {}", strip_all_parens(title), strip_all_parens(artist))
    };

    if let Ok(mut lrc_hits) = query_lrclib(&q, match_basis) {
        for h in &mut lrc_hits {
            h.source = format!("{source_tag}+LRCLIB");
            h.score = (h.score + 0.14).min(0.95);
        }
        out.extend(lrc_hits);
    }

    // If `title + artist` missed (e.g. YouTube cover artist or mismatched metadata), also try
    // title-only on LRCLIB when the title is distinctive enough and require stronger raw match (`>= 0.38`).
    let clean_t = strip_all_parens(title);
    let t_chars = clean_t.chars().count();
    let distinctive_title = (has_cjk_or_hangul(&clean_t) && t_chars >= 3) || t_chars >= 5;
    if !out.iter().any(|c| c.score >= 0.58) && !artist.trim().is_empty() && distinctive_title {
        if let Ok(lrc_hits) = query_lrclib(&clean_t, match_basis) {
            for mut h in lrc_hits {
                if h.score >= 0.38 {
                    h.source = format!("{source_tag}+LRCLIB");
                    h.score = (h.score + 0.14).min(0.95);
                    out.push(h);
                }
            }
        }
    }

    if !out.iter().any(|c| c.score >= 0.58) && (is_cjk_dominant || has_cjk_or_hangul(title)) {
        for (host, label) in [
            ("https://vocadb.net", "VocaDB"),
            ("https://utaitedb.net", "UtaiteDB"),
        ] {
            if let Ok(hits) = query_vocadb_candidates(host, label, title, match_basis) {
                for mut h in hits {
                    if h.score >= 0.50 {
                        h.source = format!("{source_tag}+{label}");
                    }
                    out.push(h);
                }
                if out.iter().any(|c| c.score >= 0.58) {
                    break;
                }
            }
        }
    }

    // Check snippet or fetched webpage from lyrics domains when LRCLIB/VocaDB missed or stayed borderline (< 0.58)
    if !out.iter().any(|c| c.score >= 0.58)
        && let Some(hit) = web_hit
    {
        let mut best_sim = if !hit.snippet.trim().is_empty() {
            lyric_similarity(match_basis, &hit.snippet)
        } else {
            0.0
        };
        if best_sim < 0.30
            && is_lyric_or_music_url(&hit.url)
            && let Ok(page_text) = fetch_url_text_for_lyric_check(&hit.url)
        {
            best_sim = best_sim.max(lyric_similarity(match_basis, &page_text));
        }
        if best_sim >= 0.30 {
            out.push(TrackCandidate {
                title: title.to_string(),
                artist: artist.to_string(),
                album: None,
                score: (0.58 + best_sim * 0.36).min(0.92),
                source: format!("{source_tag}+WebLyrics"),
                snippet: if !hit.snippet.is_empty() {
                    hit.snippet.chars().take(120).collect()
                } else {
                    match_basis.chars().take(120).collect()
                },
            });
        }
    }

    out
}

fn is_lyric_or_music_url(url: &str) -> bool {
    let low = url.to_lowercase();
    [
        "uta-net.com",
        "utaten.com",
        "kashinavi.com",
        "j-lyric.net",
        "utamap.com",
        "kkbox.com",
        "joysound.com",
        "genius.com",
        "letras.com",
        "musixmatch.com",
        "lyrics.com",
        "azlyrics.com",
        "vocaloidlyrics",
        "atwiki.jp",
        "lyricstranslate.com",
        "tunecore.co.jp",
        "youtube.com",
        "youtu.be",
    ]
    .iter()
    .any(|dom| low.contains(dom))
}

fn fetch_url_text_for_lyric_check(url: &str) -> Result<String, String> {
    let html = http_agent(8)
        .get(url)
        .header(
            "User-Agent",
            "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 Chrome/128.0 Safari/537.36",
        )
        .header("Accept-Language", "ja,en;q=0.9,es;q=0.8")
        .call()
        .map_err(|e| format!("Fetch failed: {e}"))?
        .body_mut()
        .read_to_string()
        .map_err(|e| format!("Read failed: {e}"))?;

    Ok(extract_lyric_text_from_html(&html))
}

/// Extract clean line-by-line lyric text from HTML pages (preserving line breaks for
/// `lyric_similarity` and removing `<script>`, `<style>`, and UtaTen `<rt>` furigana tags).
fn extract_lyric_text_from_html(html: &str) -> String {
    let capped = if html.len() > 524_288 {
        let mut end = 524_288;
        while !html.is_char_boundary(end) && end > 0 {
            end -= 1;
        }
        &html[..end]
    } else {
        html
    };

    // Focus on known lyric containers first when available (Uta-Net, UtaTen, J-Lyric)
    let slice = extract_first_container(capped, &[
        "id=\"kashi_area\"",
        "class=\"hiragana\"",
        "id=\"Lyric\"",
        "data-lyrics-container=\"true\"",
    ])
    .unwrap_or_else(|| {
        capped
            .find("<body")
            .map(|i| &capped[i..])
            .unwrap_or(capped)
    });

    // Strip ignored blocks (<script>, <style>, <rt>, <span class="rt"...>) case-insensitively
    let mut cleaned = strip_html_blocks(slice);
    // Preserve verse boundaries before stripping tags
    for br in ["<br>", "<br/>", "<br />", "</p>", "</div>", "</li>", "</tr>"] {
        cleaned = cleaned.replace(br, "\n");
    }
    cleaned = cleaned.replace("<BR>", "\n").replace("<BR/>", "\n");

    let mut out = String::new();
    for line in cleaned.lines() {
        let txt = strip_html_and_entities(line);
        if !txt.is_empty() {
            if !out.is_empty() {
                out.push('\n');
            }
            out.push_str(&txt);
        }
    }
    out
}

fn extract_first_container<'a>(html: &'a str, markers: &[&str]) -> Option<&'a str> {
    for marker in markers {
        if let Some(m_idx) = html.find(marker)
            && let Some(gt_rel) = html[m_idx..].find('>')
        {
            let content_start = m_idx + gt_rel + 1;
            let rest = &html[content_start..];
            // Find matching closing </div> depth cleanly for nested tags (like UtaTen <span class="ruby"> inside div)
            if let Some(end_idx) = find_closing_div_end(rest) {
                return Some(&rest[..end_idx]);
            }
            return Some(&rest[..rest.len().min(65_536)]);
        }
    }
    None
}

fn find_closing_div_end(fragment: &str) -> Option<usize> {
    let mut depth = 1_i32;
    let mut pos = 0_usize;
    let bytes = fragment.as_bytes();
    while pos < bytes.len() {
        if let Some(rel) = fragment[pos..].find('<') {
            let tag_start = pos + rel;
            let tail = &fragment[tag_start..];
            if tail.starts_with("<div") && tail.as_bytes().get(4).is_some_and(|b| b.is_ascii_whitespace() || *b == b'>') {
                depth += 1;
            } else if tail.starts_with("</div") {
                depth -= 1;
                if depth == 0 {
                    return Some(tag_start);
                }
            }
            pos = tag_start + 1;
        } else {
            break;
        }
    }
    None
}

fn strip_html_blocks(input: &str) -> String {
    let lower = input.to_lowercase();
    let mut out = String::with_capacity(input.len());
    let mut pos = 0_usize;

    while pos < input.len() {
        let next_skip = [
            ("<script", "</script>"),
            ("<style", "</style>"),
            ("<rt", "</rt>"),
            ("<span class=\"rt", "</span>"),
            ("<span class='rt", "</span>"),
        ]
        .iter()
        .filter_map(|(open, close)| lower[pos..].find(open).map(|rel| (pos + rel, *close)))
        .min_by_key(|(idx, _)| *idx);

        let Some((skip_start, close_tag)) = next_skip else {
            out.push_str(&input[pos..]);
            break;
        };

        out.push_str(&input[pos..skip_start]);
        if let Some(close_rel) = lower[skip_start..].find(close_tag) {
            pos = skip_start + close_rel + close_tag.len();
        } else {
            break;
        }
    }
    out
}

struct SearxngPacer {
    last_call: Option<std::time::Instant>,
    default_cooldown_until: Option<std::time::Instant>,
}

static SEARXNG_PACER: std::sync::Mutex<SearxngPacer> = std::sync::Mutex::new(SearxngPacer {
    last_call: None,
    default_cooldown_until: None,
});

fn pace_searxng_call() {
    if let Ok(mut guard) = SEARXNG_PACER.lock() {
        if let Some(prev) = guard.last_call {
            let elapsed = prev.elapsed();
            let min_gap = std::time::Duration::from_millis(1150);
            if elapsed < min_gap {
                std::thread::sleep(min_gap - elapsed);
            }
        }
        guard.last_call = Some(std::time::Instant::now());
    }
}

fn searxng_default_in_cooldown() -> bool {
    SEARXNG_PACER
        .lock()
        .ok()
        .and_then(|g| g.default_cooldown_until)
        .is_some_and(|until| std::time::Instant::now() < until)
}

fn fetch_searxng_url(url: &str, base: &str) -> Result<String, String> {
    pace_searxng_call();
    http_agent(10)
        .get(url)
        .header("User-Agent", "Utakiri/0.1.3 (Malabi)")
        .call()
        .map_err(|e| format!("SearXNG request failed ({base}): {e}"))?
        .body_mut()
        .read_to_string()
        .map_err(|e| format!("SearXNG read failed: {e}"))
}

fn query_searxng_json(base_url: &str, query: &str) -> Result<Vec<WebSearchHit>, String> {
    let mut base = normalize_base_url(base_url, "");
    if let Some(stripped) = base.strip_suffix("/search") {
        base = stripped.trim_end_matches('/').to_string();
    }
    if base.is_empty() {
        return Err("Empty SearXNG IP/URL".to_string());
    }

    let q_enc = url_encode(query);
    if !searxng_default_in_cooldown() {
        let default_url = format!("{base}/search?q={q_enc}&format=json");
        let body = fetch_searxng_url(&default_url, &base)?;
        let (hits, has_unresponsive) = parse_searxng_payload(&body)?;
        if !hits.is_empty() {
            return Ok(hits);
        }
        if has_unresponsive && let Ok(mut guard) = SEARXNG_PACER.lock() {
            guard.default_cooldown_until =
                Some(std::time::Instant::now() + std::time::Duration::from_secs(120));
        }
    }

    // Fallback (or cooldown fast-path) when default engines (ddg/google cse) are suspended:
    // explicitly query reliable non-suspended engines supported by SearXNG without Bing off-topic clutter.
    let alt_url = format!("{base}/search?q={q_enc}&format=json&engines=yahoo%2Cstartpage%2Cyoutube");
    let alt_body = fetch_searxng_url(&alt_url, &base)?;
    let (alt_hits, _) = parse_searxng_payload(&alt_body)?;
    Ok(alt_hits)
}

fn parse_searxng_payload(body: &str) -> Result<(Vec<WebSearchHit>, bool), String> {
    let root: serde_json::Value =
        serde_json::from_str(body).map_err(|e| format!("SearXNG JSON error: {e}"))?;
    let has_unresponsive = root["unresponsive_engines"]
        .as_array()
        .is_some_and(|a| !a.is_empty());

    let mut hits: Vec<WebSearchHit> = root["results"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|r| {
            let title = r["title"].as_str()?.trim().to_string();
            let url = r["url"].as_str()?.trim().to_string();
            let snippet = r["content"].as_str().unwrap_or("").trim().to_string();
            if title.is_empty()
                || url.is_empty()
                || url.starts_with("http:///")
                || url.contains("weblio.jp")
                || url.contains("eikaiwa.dmm.com")
                || url.contains("nativecamp.net")
            {
                return None;
            }
            Some(WebSearchHit {
                title,
                url,
                snippet,
                engine: r["engine"].as_str().unwrap_or("searxng").to_string(),
            })
        })
        .take(24)
        .collect();

    // Prioritize dedicated lyric portals, then clean `(title, artist)` titles (like `Artist「Title」`), then YouTube/other.
    hits.sort_by_key(|h| {
        if is_lyric_or_music_url(&h.url) && !h.url.contains("youtube.com") && !h.url.contains("youtu.be") {
            0_u8
        } else if clean_web_result_to_song(&h.title).is_some_and(|(_, a)| !a.is_empty()) {
            1_u8
        } else if is_lyric_or_music_url(&h.url) {
            2_u8
        } else {
            3_u8
        }
    });
    hits.truncate(12);
    Ok((hits, has_unresponsive))
}

#[cfg(test)]
fn parse_searxng_json(body: &str) -> Result<Vec<WebSearchHit>, String> {
    parse_searxng_payload(body).map(|(hits, _)| hits)
}

fn query_brave_json(api_key: &str, query: &str) -> Result<Vec<WebSearchHit>, String> {
    let url = format!(
        "https://api.search.brave.com/res/v1/web/search?q={}&count=8",
        url_encode(query)
    );
    let body = http_agent(10)
        .get(&url)
        .header("Accept", "application/json")
        .header("X-Subscription-Token", api_key)
        .call()
        .map_err(|e| format!("Brave Search failed: {e}"))?
        .body_mut()
        .read_to_string()
        .map_err(|e| format!("Brave Search read error: {e}"))?;
    parse_brave_json(&body)
}

fn parse_brave_json(body: &str) -> Result<Vec<WebSearchHit>, String> {
    let root: serde_json::Value =
        serde_json::from_str(body).map_err(|e| format!("Brave JSON error: {e}"))?;
    Ok(root["web"]["results"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|r| {
            let title = r["title"].as_str()?.trim().to_string();
            let url = r["url"].as_str()?.trim().to_string();
            let snippet = r["description"].as_str().unwrap_or("").trim().to_string();
            if title.is_empty() || url.is_empty() {
                return None;
            }
            Some(WebSearchHit {
                title,
                url,
                snippet,
                engine: "brave".to_string(),
            })
        })
        .take(8)
        .collect())
}

fn query_serper_json(api_key: &str, query: &str) -> Result<Vec<WebSearchHit>, String> {
    let payload = serde_json::json!({ "q": query, "num": 8 });
    let body = http_agent(10)
        .post("https://google.serper.dev/search")
        .header("X-API-KEY", api_key)
        .send_json(&payload)
        .map_err(|e| format!("Serper failed: {e}"))?
        .body_mut()
        .read_to_string()
        .map_err(|e| format!("Serper read error: {e}"))?;
    parse_serper_json(&body)
}

fn parse_serper_json(body: &str) -> Result<Vec<WebSearchHit>, String> {
    let root: serde_json::Value =
        serde_json::from_str(body).map_err(|e| format!("Serper JSON error: {e}"))?;
    Ok(root["organic"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|r| {
            let title = r["title"].as_str()?.trim().to_string();
            let url = r["link"].as_str()?.trim().to_string();
            let snippet = r["snippet"].as_str().unwrap_or("").trim().to_string();
            if title.is_empty() || url.is_empty() {
                return None;
            }
            Some(WebSearchHit {
                title,
                url,
                snippet,
                engine: "serper".to_string(),
            })
        })
        .take(8)
        .collect())
}

fn query_youtube_search_hits(query: &str) -> Result<Vec<WebSearchHit>, String> {
    let url = format!("https://www.youtube.com/results?search_query={}", url_encode(query));
    let html = http_agent(8)
        .get(&url)
        .header(
            "User-Agent",
            "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 Chrome/128.0 Safari/537.36",
        )
        .header("Accept-Language", "en,es;q=0.9,ja;q=0.8")
        .call()
        .map_err(|e| format!("YouTube request failed: {e}"))?
        .body_mut()
        .read_to_string()
        .map_err(|e| format!("YouTube read failed: {e}"))?;
    Ok(parse_youtube_search_hits(&html))
}

fn parse_youtube_search_hits(html: &str) -> Vec<WebSearchHit> {
    let marker = "var ytInitialData = ";
    let Some(start_rel) = html.find(marker) else {
        return Vec::new();
    };
    let json_start = start_rel + marker.len();
    let Some(end_rel) = html[json_start..].find(";</script>") else {
        return Vec::new();
    };
    let Ok(root) = serde_json::from_str::<serde_json::Value>(&html[json_start..json_start + end_rel])
    else {
        return Vec::new();
    };

    let mut hits = Vec::new();
    collect_youtube_renderers(&root, &mut hits);
    hits
}

fn collect_youtube_renderers(val: &serde_json::Value, out: &mut Vec<WebSearchHit>) {
    if out.len() >= 6 {
        return;
    }
    if let Some(vr) = val.get("videoRenderer") {
        let vid_id = vr["videoId"].as_str().unwrap_or("");
        let title = vr["title"]["runs"]
            .as_array()
            .and_then(|arr| arr.first())
            .and_then(|r| r["text"].as_str())
            .or_else(|| vr["title"]["simpleText"].as_str())
            .unwrap_or("")
            .trim()
            .to_string();
        let owner = vr["ownerText"]["runs"]
            .as_array()
            .and_then(|arr| arr.first())
            .and_then(|r| r["text"].as_str())
            .unwrap_or("")
            .trim();
        let snippet = vr["detailedMetadataSnippets"]
            .as_array()
            .and_then(|arr| arr.first())
            .and_then(|s| s["snippetText"]["runs"].as_array())
            .map(|runs| {
                runs.iter()
                    .filter_map(|r| r["text"].as_str())
                    .collect::<String>()
            })
            .unwrap_or_default();

        if !vid_id.is_empty() && !title.is_empty() {
            let full_title = if owner.is_empty() {
                title
            } else {
                format!("{title} - {owner}")
            };
            out.push(WebSearchHit {
                title: full_title,
                url: format!("https://www.youtube.com/watch?v={vid_id}"),
                snippet,
                engine: "youtube".to_string(),
            });
        }
        return;
    }

    match val {
        serde_json::Value::Array(arr) => {
            for item in arr {
                collect_youtube_renderers(item, out);
                if out.len() >= 6 {
                    break;
                }
            }
        }
        serde_json::Value::Object(map) => {
            for (_, v) in map {
                collect_youtube_renderers(v, out);
                if out.len() >= 6 {
                    break;
                }
            }
        }
        _ => {}
    }
}

static YAHOO_JP_PACER: std::sync::Mutex<SearxngPacer> = std::sync::Mutex::new(SearxngPacer {
    last_call: None,
    default_cooldown_until: None,
});

fn query_yahoo_jp_hits(full_query: &str) -> Result<Vec<WebSearchHit>, String> {
    if let Ok(mut guard) = YAHOO_JP_PACER.lock() {
        let now = std::time::Instant::now();
        if let Some(until) = guard.default_cooldown_until
            && now < until
        {
            return Err("Yahoo JP in 429 cooldown".to_string());
        }
        if let Some(prev) = guard.last_call {
            let elapsed = prev.elapsed();
            let min_gap = std::time::Duration::from_millis(1100);
            if elapsed < min_gap {
                std::thread::sleep(min_gap - elapsed);
            }
        }
        guard.last_call = Some(std::time::Instant::now());
    }

    let url = format!(
        "https://search.yahoo.co.jp/search?p={}",
        url_encode(full_query)
    );
    let html = match http_agent(8)
        .get(&url)
        .header(
            "User-Agent",
            "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 Chrome/128.0 Safari/537.36",
        )
        .header("Accept-Language", "ja,en;q=0.9")
        .call()
    {
        Ok(mut resp) => resp
            .body_mut()
            .read_to_string()
            .map_err(|e| format!("Yahoo JP read failed: {e}"))?,
        Err(e) => {
            let msg = e.to_string();
            if (msg.contains("429") || msg.contains("503"))
                && let Ok(mut guard) = YAHOO_JP_PACER.lock()
            {
                guard.default_cooldown_until =
                    Some(std::time::Instant::now() + std::time::Duration::from_secs(30));
            }
            return Err(format!("Yahoo JP request failed: {msg}"));
        }
    };

    Ok(parse_yahoo_jp_hits(&html))
}

fn parse_yahoo_jp_hits(html: &str) -> Vec<WebSearchHit> {
    let body = html.find("<body").map(|i| &html[i..]).unwrap_or(html);
    let mut hits = Vec::new();
    let mut pos = 0_usize;

    // Extract `<a href="...">...<h3...>...</h3>...</a>` anchors carrying real target URLs
    while let Some(rel) = body[pos..].find("<a ") {
        let a_start = pos + rel;
        let Some(end_rel) = body[a_start..].find("</a>") else {
            break;
        };
        let a_block = &body[a_start..a_start + end_rel + 4];
        pos = a_start + end_rel + 4;

        if !(a_block.contains("<h3") || a_block.contains("sw-Card__title")) {
            continue;
        }
        let href = extract_attr_value(a_block, "href").unwrap_or_default();
        let target_url = unwrap_yahoo_redirect(&href);
        let h3_inner = extract_tag_inner_by_marker(a_block, "<h3", "</h3>")
            .into_iter()
            .next()
            .unwrap_or_else(|| a_block.to_string());
        let stripped = strip_html_and_entities(&h3_inner);
        if let Some((title, artist)) = clean_web_result_to_song(&stripped) {
            let full_title = if artist.is_empty() {
                title
            } else {
                format!("{title} - {artist}")
            };
            if !hits.iter().any(|h: &WebSearchHit| h.title == full_title) {
                hits.push(WebSearchHit {
                    title: full_title,
                    url: if target_url.is_empty() {
                        "https://search.yahoo.co.jp".to_string()
                    } else {
                        target_url
                    },
                    snippet: String::new(),
                    engine: "yahoo_jp".to_string(),
                });
                if hits.len() >= 8 {
                    break;
                }
            }
        }
    }

    if !hits.is_empty() {
        return hits;
    }

    // Fallback for synthetic/minimal HTML without wrapping `<a>` around `<h3>`
    parse_yahoo_jp_titles(html)
        .into_iter()
        .map(|(t, a)| WebSearchHit {
            title: if a.is_empty() { t } else { format!("{t} - {a}") },
            url: "https://search.yahoo.co.jp".to_string(),
            snippet: String::new(),
            engine: "yahoo_jp".to_string(),
        })
        .collect()
}

fn extract_attr_value(tag_fragment: &str, attr: &str) -> Option<String> {
    let needle = format!("{attr}=\"");
    let start = tag_fragment.find(&needle)? + needle.len();
    let end = tag_fragment[start..].find('"')?;
    Some(tag_fragment[start..start + end].replace("&amp;", "&"))
}

fn unwrap_yahoo_redirect(raw_href: &str) -> String {
    if let Some(ru_idx) = raw_href.find("/RU=") {
        let rest = &raw_href[ru_idx + 4..];
        let enc = rest.split('/').next().unwrap_or(rest);
        if let Some(decoded) = percent_decode_str(enc)
            && (decoded.starts_with("http://") || decoded.starts_with("https://"))
        {
            return decoded;
        }
    }
    raw_href.to_string()
}

fn percent_decode_str(input: &str) -> Option<String> {
    let mut bytes = Vec::with_capacity(input.len());
    let raw = input.as_bytes();
    let mut i = 0;
    while i < raw.len() {
        if raw[i] == b'%'
            && i + 2 < raw.len()
            && let Ok(hex) = std::str::from_utf8(&raw[i + 1..i + 3])
            && let Ok(val) = u8::from_str_radix(hex, 16)
        {
            bytes.push(val);
            i += 3;
            continue;
        }
        bytes.push(raw[i]);
        i += 1;
    }
    String::from_utf8(bytes).ok()
}

fn parse_yahoo_jp_titles(html: &str) -> Vec<(String, String)> {
    // Skip `<head>` / `<style>` CSS rules (e.g. `.sw-Card__titleCaption`) by scanning from `<body>`.
    let body = html.find("<body").map(|i| &html[i..]).unwrap_or(html);
    let mut raw_blocks = extract_tag_inner_by_marker(body, "<h3", "</h3>");
    if raw_blocks.is_empty() {
        raw_blocks = extract_tag_inner_by_marker(body, "sw-Card__title\"", "</");
    }

    let mut out = Vec::new();
    for raw in raw_blocks {
        let stripped = strip_html_and_entities(&raw);
        if let Some((title, artist)) = clean_web_result_to_song(&stripped)
            && !out.iter().any(|(t, _): &(String, String)| t == &title)
        {
            out.push((title, artist));
            if out.len() >= 6 {
                break;
            }
        }
    }
    out
}

fn extract_tag_inner_by_marker(html: &str, marker: &str, end_tag: &str) -> Vec<String> {
    let mut results = Vec::new();
    let mut pos = 0;
    while let Some(rel) = html[pos..].find(marker) {
        let m_idx = pos + rel;
        let Some(gt_rel) = html[m_idx..].find('>') else {
            break;
        };
        let content_start = m_idx + gt_rel + 1;
        let Some(end_rel) = html[content_start..].find(end_tag) else {
            break;
        };
        results.push(html[content_start..content_start + end_rel].to_string());
        pos = content_start + end_rel + end_tag.len();
    }
    results
}

fn strip_html_and_entities(raw: &str) -> String {
    let mut no_tags = String::with_capacity(raw.len());
    let mut in_tag = false;
    for ch in raw.chars() {
        match ch {
            '<' => in_tag = true,
            '>' => in_tag = false,
            _ if !in_tag => no_tags.push(ch),
            _ => {}
        }
    }
    no_tags
        .replace("&amp;", "&")
        .replace("&quot;", "\"")
        .replace("&#39;", "'")
        .replace("&#x27;", "'")
        .replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&nbsp;", " ")
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
}

fn clean_web_result_to_song(raw: &str) -> Option<(String, String)> {
    let mut s = raw.trim().to_string();
    if s.is_empty()
        || matches!(
            s.as_str(),
            "試聴" | "歌詞" | "動画" | "画像" | "ニュース" | "検索" | "すべて" | "他の人はこちらも検索"
        )
        || s.ends_with("の動画")
        || s.ends_with("歌詞の動画")
        || s.contains("タイピング練習")
        || s.starts_with("歌詞検索サービス")
        || s.starts_with("歌詞検索サイト")
        || s.starts_with("歌詞検索 ")
        || s.starts_with("歌詞全文")
        || s.contains("を英語で教えて")
    {
        return None;
    }

    // Remove common Japanese/international video & lyrics site suffixes
    for suffix in [
        " - YouTube",
        " | TuneCore Japan",
        " - LETRAS.COM",
        " - Letras.com",
        " - Genius",
        " - Musixmatch",
        " - ニコニコ動画",
        "_哔哩哔哩",
        " - 歌ネット",
        " - うたてん",
        " - UtaTen",
        " - 歌詞検索J-Lyric.net",
        " - JOYSOUND.com",
        "-カラオケ・歌詞検索",
        " - 歌詞タイム",
        " - 初音ミク Wiki - atwiki（アットウィキ）",
        " - 初音ミク Wiki",
        " - Vocaloid Lyrics Wiki - Miraheze",
        " - Vocaloid Lyrics Wiki",
        " (Official Music Video)",
        " (Official Video)",
        " (Lyrics)",
        " (Letra)",
        "ふりがな付",
        "の歌詞",
        " 歌詞",
        "歌詞",
    ] {
        if let Some(stripped) = s.strip_suffix(suffix) {
            s = stripped.trim().to_string();
        }
    }

    for prefix in ["歌詞 | ", "歌詞 |", "Lyrics | ", "Letra | "] {
        if let Some(rest) = s.strip_prefix(prefix) {
            s = rest.trim().to_string();
        }
    }

    // Strip leading/trailing bracketed tags like 【MMD】 or 【初音ミク】
    loop {
        let trimmed = s.trim();
        if trimmed.starts_with('【')
            && let Some(end) = trimmed.find('】')
        {
            s = trimmed[end + '】'.len_utf8()..].trim().to_string();
            continue;
        }
        if trimmed.starts_with('[')
            && let Some(end) = trimmed.find(']')
        {
            s = trimmed[end + 1..].trim().to_string();
            continue;
        }
        break;
    }
    if let Some(idx) = s.find('【') {
        let head = s[..idx].trim();
        if head.chars().count() >= 2 {
            s = head.to_string();
        }
    }

    // Split `Title 歌詞 Artist ...` (e.g. UtaTen headings) or `Titleの歌詞 | Artist`
    let (title, artist) = if let Some((l, r)) = s.split_once(" 歌詞 ") {
        let clean_r = r.trim().trim_end_matches("ふりがな付").trim().to_string();
        (l.trim().to_string(), clean_r)
    } else if let Some((l, r)) = s.split_once(" by ") {
        (l.trim().to_string(), r.trim().to_string())
    } else if let Some((l, r)) = s.split_once(" | ") {
        let clean_l = l.trim().trim_end_matches("の歌詞").trim().to_string();
        (clean_l, r.trim().to_string())
    } else if let Some((l, r)) = s.split_once(" / ") {
        (l.trim().to_string(), r.trim().to_string())
    } else if let Some((l, r)) = s.split_once("／") {
        (l.trim().to_string(), r.trim().to_string())
    } else if let Some((l, r)) = s.split_once(" - ") {
        (l.trim().to_string(), r.trim().to_string())
    } else if let Some((artist_part, quoted_title)) = extract_jp_quoted_song(&s) {
        (quoted_title, artist_part)
    } else {
        (s.trim().to_string(), String::new())
    };

    if title.chars().count() < 2 || title.chars().count() > 60 {
        return None;
    }
    Some((title, artist))
}

fn extract_jp_quoted_song(raw: &str) -> Option<(String, String)> {
    for (open, close) in [('「', '」'), ('『', '』')] {
        let Some(o_idx) = raw.find(open) else {
            continue;
        };
        let rest = &raw[o_idx + open.len_utf8()..];
        let Some(c_rel) = rest.find(close) else {
            continue;
        };
        let title = rest[..c_rel].trim().to_string();
        if title.chars().count() < 2
            || title.chars().count() > 50
            || title.contains("歌詞")
            || title.contains("Official")
        {
            continue;
        }
        let mut artist = raw[..o_idx].trim().to_string();
        for prefix in ["歌ってみた", "弾き語り", "cover", "Cover"] {
            artist = artist.trim_start_matches(prefix).trim().to_string();
        }
        return Some((artist, title));
    }
    None
}

fn fetch_vocadb_items(base_url: &str, query: &str) -> Result<Vec<serde_json::Value>, String> {
    let url = format!(
        "{base_url}/api/songs?query={}&maxResults=4&fields=Lyrics,Names,Artists",
        url_encode(query)
    );
    let body = http_agent(8)
        .get(&url)
        .header("User-Agent", "Utakiri/0.1.2 (Malabi)")
        .call()
        .map_err(|e| format!("VocaDB request failed: {e}"))?
        .body_mut()
        .read_to_string()
        .map_err(|e| format!("VocaDB read failed: {e}"))?;
    let root: serde_json::Value =
        serde_json::from_str(&body).map_err(|e| format!("VocaDB JSON error: {e}"))?;
    Ok(root["items"].as_array().cloned().unwrap_or_default())
}

fn extract_vocadb_english_names(item: &serde_json::Value) -> (Option<String>, Option<String>) {
    let orig_name = item["name"].as_str().unwrap_or("").trim();
    let mut romaji: Option<String> = None;
    let mut english: Option<String> = None;

    if let Some(names) = item["names"].as_array() {
        for n in names {
            let lang = n["language"].as_str().unwrap_or("");
            let val = n["value"].as_str().unwrap_or("").trim();
            if val.is_empty() || !val.chars().any(|c| c.is_ascii_alphabetic()) {
                continue;
            }
            if lang == "Romaji" && romaji.is_none() {
                romaji = Some(val.to_string());
            } else if lang == "English" && english.is_none() {
                english = Some(val.to_string());
            }
        }
    }

    let title_out = romaji.or(english).map(|lat| {
        if !orig_name.is_empty() && has_cjk_or_hangul(orig_name) {
            format!("{lat} ({orig_name})")
        } else {
            lat
        }
    });

    let mut producer: Option<String> = None;
    let mut vocalist: Option<String> = None;
    if let Some(artists) = item["artists"].as_array() {
        for a in artists {
            let cat = a["categories"].as_str().unwrap_or("");
            let is_prod = cat.contains("Producer");
            let is_voc = cat.contains("Vocalist");
            if (!is_prod && !is_voc) || (is_prod && producer.is_some()) || (is_voc && vocalist.is_some()) {
                continue;
            }
            let raw_name = a["name"].as_str().unwrap_or("").trim();
            let resolved = if !raw_name.is_empty() && !needs_title_translation(raw_name) {
                Some(raw_name.to_string())
            } else {
                a["artist"]["additionalNames"].as_str().and_then(|add| {
                    add.split(',')
                        .map(|s| s.trim())
                        .find(|s| {
                            !s.is_empty()
                                && !needs_title_translation(s)
                                && s.chars().any(|c| c.is_ascii_alphabetic())
                        })
                        .map(|s| s.to_string())
                })
            };
            if let Some(name) = resolved {
                if is_prod && producer.is_none() {
                    producer = Some(name);
                } else if is_voc && vocalist.is_none() {
                    vocalist = Some(name);
                }
            }
        }
    }
    let artist_parts: Vec<String> = [producer, vocalist].into_iter().flatten().collect();
    let artist_out = if artist_parts.is_empty() {
        None
    } else {
        Some(artist_parts.join(" / "))
    };

    (title_out, artist_out)
}

fn query_vocadb_candidates(
    base_url: &str,
    label: &str,
    title_query: &str,
    full_transcript: &str,
) -> Result<Vec<TrackCandidate>, String> {
    let mut search_terms = vec![title_query.trim().to_string()];
    let no_parens = strip_all_parens(title_query);
    if no_parens.chars().count() >= 2 && !search_terms.contains(&no_parens) {
        search_terms.push(no_parens.clone());
    }
    // Headings like "羽生まゐご 懺悔参り" include producer + title; VocaDB song search matches title alone.
    for tok in no_parens.split_whitespace().rev() {
        if tok.chars().count() >= 2 && !search_terms.iter().any(|s| s == tok) {
            search_terms.push(tok.to_string());
        }
    }

    let mut items = Vec::new();
    for term in search_terms {
        if term.is_empty() {
            continue;
        }
        if let Ok(found) = fetch_vocadb_items(base_url, &term)
            && !found.is_empty()
        {
            items = found;
            break;
        }
    }
    let mut out = Vec::new();

    for item in items {
        let name = item["name"].as_str().unwrap_or("").trim();
        if name.is_empty() {
            continue;
        }
        let artist = item["artistString"].as_str().unwrap_or("").trim().to_string();
        let orig_lyrics = item["lyrics"]
            .as_array()
            .and_then(|arr| {
                arr.iter()
                    .find(|l| l["translationType"].as_str() == Some("Original"))
                    .or_else(|| arr.first())
            })
            .and_then(|l| l["value"].as_str())
            .unwrap_or("");

        if orig_lyrics.trim().is_empty() {
            if name == no_parens || no_parens.contains(name) {
                out.push(TrackCandidate {
                    title: name.to_string(),
                    artist,
                    album: None,
                    score: 0.38,
                    source: format!("Yahoo JP + {label} (unverified)"),
                    snippet: full_transcript.chars().take(120).collect(),
                });
            }
            continue;
        }

        let sim = lyric_similarity(full_transcript, orig_lyrics);
        if sim >= 0.30 {
            out.push(TrackCandidate {
                title: name.to_string(),
                artist,
                album: None,
                score: (0.58 + sim * 0.39).min(0.97),
                source: format!("Yahoo JP + {label}"),
                snippet: orig_lyrics.lines().take(3).collect::<Vec<_>>().join(" / "),
            });
        }
    }
    Ok(out)
}

fn query_vocadb_english_meta(title: &str, artist: &str) -> Option<(Option<String>, Option<String>)> {
    let clean_t = strip_all_parens(title);
    if clean_t.chars().count() < 2 {
        return None;
    }
    for host in ["https://vocadb.net", "https://utaitedb.net"] {
        let Ok(items) = fetch_vocadb_items(host, &clean_t) else {
            continue;
        };
        for item in items {
            let name = item["name"].as_str().unwrap_or("").trim();
            let item_art = item["artistString"].as_str().unwrap_or("").trim();
            if name != clean_t && !name.contains(&clean_t) {
                continue;
            }
            if !artist.trim().is_empty() && !item_art.is_empty() && !artists_compatible(artist, item_art) {
                // Allow exact song match if it has names and artist is generic/empty
                let first_producer = item["artists"]
                    .as_array()
                    .and_then(|arr| arr.first())
                    .and_then(|a| a["name"].as_str())
                    .unwrap_or("");
                if !first_producer.is_empty() && !artists_compatible(artist, first_producer) {
                    continue;
                }
            }
            let (t_out, a_out) = extract_vocadb_english_names(&item);
            if t_out.is_some() || a_out.is_some() {
                return Some((t_out, a_out));
            }
        }
    }
    None
}

/// Look up international English release title/artist from Apple iTunes US storefront.
/// For CJK/Hangul titles, resolves the exact JP `trackId` first so an artist-only US fallback
/// match can never substitute an unrelated English track by the same artist (e.g. `BLEED` for `マイミライ`).
fn query_itunes_us_english(title: &str, artist: &str) -> Option<(Option<String>, Option<String>)> {
    let clean_t = strip_all_parens(title);
    let clean_a = strip_all_parens(artist);
    let term = if clean_a.is_empty() {
        clean_t.clone()
    } else {
        format!("{clean_t} {clean_a}")
    };
    if term.chars().count() < 2 {
        return None;
    }

    let cjk_title = has_cjk_or_hangul(&clean_t);
    let norm_clean_t = normalize_for_match(&clean_t);
    let mut verified_track_id: Option<u64> = None;

    if cjk_title {
        let jp_url = format!(
            "https://itunes.apple.com/search?term={}&entity=song&limit=5&country=jp",
            url_encode(&term)
        );
        if let Ok(mut resp) = http_agent(6)
            .get(&jp_url)
            .header("User-Agent", "Utakiri/0.1 (Malabi)")
            .call()
            && let Ok(jp_body) = resp.body_mut().read_to_string()
            && let Ok(jp_root) = serde_json::from_str::<serde_json::Value>(&jp_body)
            && let Some(jp_results) = jp_root["results"].as_array()
        {
            for item in jp_results {
                let Some(track) = item["trackName"].as_str() else {
                    continue;
                };
                let norm_tr = normalize_for_match(track);
                if norm_tr == norm_clean_t || norm_tr.contains(&norm_clean_t) {
                    verified_track_id = item["trackId"].as_u64();
                    break;
                }
            }
        }
    }

    let mut t_out: Option<String> = None;
    let mut a_out: Option<String> = None;

    if let Some(tid) = verified_track_id {
        let lookup_url = format!("https://itunes.apple.com/lookup?id={tid}&country=us");
        if let Ok(mut resp) = http_agent(6)
            .get(&lookup_url)
            .header("User-Agent", "Utakiri/0.1 (Malabi)")
            .call()
            && let Ok(l_body) = resp.body_mut().read_to_string()
            && let Ok(l_root) = serde_json::from_str::<serde_json::Value>(&l_body)
            && let Some(item) = l_root["results"].as_array().and_then(|r| r.first())
        {
            let track = item["trackName"].as_str().unwrap_or("").trim();
            let it_artist = item["artistName"].as_str().unwrap_or("").trim();
            if !track.is_empty()
                && !is_cover_or_karaoke_track(track)
                && !needs_title_translation(track)
                && track.chars().filter(|c| c.is_ascii_alphabetic()).count() >= 3
            {
                t_out = Some(format!("{track} ({clean_t})"));
            }
            if !it_artist.is_empty()
                && !is_cover_or_karaoke_track(it_artist)
                && !needs_title_translation(it_artist)
                && it_artist.chars().filter(|c| c.is_ascii_alphabetic()).count() >= 2
            {
                a_out = Some(it_artist.to_string());
            }
        }
    }

    if t_out.is_some() && a_out.is_some() {
        return Some((t_out, a_out));
    }

    let url = format!(
        "https://itunes.apple.com/search?term={}&entity=song&limit=5&country=us",
        url_encode(&term)
    );
    let body = http_agent(6)
        .get(&url)
        .header("User-Agent", "Utakiri/0.1 (Malabi)")
        .call()
        .ok()?
        .body_mut()
        .read_to_string()
        .ok()?;
    let root: serde_json::Value = serde_json::from_str(&body).ok()?;
    let results = root["results"].as_array()?;

    for item in results {
        let track = item["trackName"].as_str().unwrap_or("").trim();
        let it_artist = item["artistName"].as_str().unwrap_or("").trim();
        if track.is_empty()
            || is_cover_or_karaoke_track(track)
            || is_cover_or_karaoke_track(it_artist)
        {
            continue;
        }
        let latin_title = !cjk_title
            && !needs_title_translation(track)
            && track.chars().filter(|c| c.is_ascii_alphabetic()).count() >= 3
            && {
                let norm_tr = normalize_for_match(track);
                norm_tr == norm_clean_t || norm_tr.contains(&norm_clean_t)
            };
        let latin_artist = !it_artist.is_empty()
            && !needs_title_translation(it_artist)
            && it_artist.chars().filter(|c| c.is_ascii_alphabetic()).count() >= 2;
        if t_out.is_none() && latin_title {
            t_out = Some(track.to_string());
        }
        if a_out.is_none() && latin_artist {
            a_out = Some(it_artist.to_string());
        }
        if t_out.is_some() || a_out.is_some() {
            return Some((t_out, a_out));
        }
    }
    (t_out.is_some() || a_out.is_some()).then_some((t_out, a_out))
}

/// Prefer international/English/romaji song titles & artist names (as commonly searched on YouTube)
/// whenever available:
/// 1) Existing Genius `"Original (English)"` annotations -> `"English (Original)"`
/// 2) Genius international title lookup
/// 3) Apple iTunes US (`country=us`) official release title
/// 4) Optional Ollama lookup (official/YouTube title)
/// 5) MyMemory (`ja/ko -> en`) fallback
pub fn translate_song_metadata(
    title: &str,
    artist: &str,
    detected_lang: &str,
    use_ollama: bool,
    ollama_url: &str,
    ollama_model: &str,
) -> (String, String) {
    let mut out_title = format_english_preferred_title(title);
    let mut out_artist = format_english_preferred_artist(artist);

    let artist_needs_tr = |s: &str| {
        needs_title_translation(s) || (has_cjk_or_hangul(s) && !s.contains('('))
    };

    if !needs_title_translation(&out_title) && !artist_needs_tr(&out_artist) {
        return (out_title, out_artist);
    }

    // Step 2: Genius international/romanized lookup
    if let Some((gt, ga)) = query_genius_english_meta(&out_title, &out_artist) {
        if needs_title_translation(&out_title)
            && let Some(t) = gt
        {
            out_title = t;
        }
        if artist_needs_tr(&out_artist)
            && let Some(a) = ga
        {
            out_artist = a;
        }
    }

    // Step 2b: VocaDB / UtaiteDB romaji & English names (ideal for Vocaloid/Utaite songs)
    if (needs_title_translation(&out_title) || artist_needs_tr(&out_artist))
        && let Some((vt, va)) = query_vocadb_english_meta(&out_title, &out_artist)
    {
        if needs_title_translation(&out_title)
            && let Some(t) = vt
        {
            out_title = t;
        }
        if artist_needs_tr(&out_artist)
            && let Some(a) = va
        {
            out_artist = a;
        }
    }

    // Step 3: iTunes US storefront
    if (needs_title_translation(&out_title) || needs_title_translation(&out_artist))
        && let Some((it_t, it_a)) = query_itunes_us_english(&out_title, &out_artist)
    {
        if needs_title_translation(&out_title)
            && let Some(t) = it_t
        {
            out_title = t;
        }
        if needs_title_translation(&out_artist)
            && let Some(a) = it_a
        {
            out_artist = a;
        }
    }

    // Step 4: Ollama fallback for known YouTube/anime/Vocaloid English/romaji titles
    if (needs_title_translation(&out_title) || needs_title_translation(&out_artist)) && use_ollama {
        let prompt = format!(
            "Translate or romanize THIS EXACT song title into its English or well-known romaji title (preserving the exact meaning or reading of the original title—NEVER substitute a different song by the same artist). Also give the romanized artist name. Reply strictly as JSON: {{\"title\":\"...\",\"artist\":\"...\"}}\nOriginal title: {out_title}\nOriginal artist: {out_artist}"
        );
        if let Ok(Some((llm_t, llm_a))) = run_ollama_json(&prompt, ollama_url, ollama_model) {
            if needs_title_translation(&out_title)
                && !llm_t.is_empty()
                && !llm_t.eq_ignore_ascii_case(out_title.trim())
            {
                out_title = format!("{llm_t} ({})", strip_all_parens(&out_title));
            }
            if needs_title_translation(&out_artist) && !llm_a.is_empty() {
                out_artist = llm_a;
            }
        }
    }

    // Step 5: MyMemory English translation fallback
    if needs_title_translation(&out_title) {
        let clean_t = strip_all_parens(&out_title);
        let src = cjk_source_lang(&clean_t, detected_lang);
        if let Some(tr) = translate_text_mymemory(&clean_t, src, "en") {
            out_title = format!("{tr} ({clean_t})");
        }
    }
    if needs_title_translation(&out_artist) {
        let clean_a = strip_all_parens(&out_artist);
        let src = cjk_source_lang(&clean_a, detected_lang);
        if let Some(tr) = translate_text_mymemory(&clean_a, src, "en") {
            out_artist = tr;
        }
    }

    (out_title, out_artist)
}

/// Compare short live-sung transcript (or `\n`-separated multi-window chunks) against full
/// song lyrics using character trigram containment plus best sliding-window Levenshtein similarity.
pub fn lyric_similarity(transcript: &str, full_lyrics: &str) -> f32 {
    let mut best = lyric_similarity_single(transcript, full_lyrics);
    let chunks: Vec<&str> = transcript
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty())
        .collect();
    if chunks.len() > 1 {
        for chunk in chunks {
            let chunk_clean = clean_transcript(chunk);
            if has_substantial_lyrics(&chunk_clean) {
                let s = lyric_similarity_single(&chunk_clean, full_lyrics) * 0.96;
                if s > best {
                    best = s;
                }
            }
        }
    }
    best
}

fn lyric_similarity_single(transcript: &str, full_lyrics: &str) -> f32 {
    let q = normalize_for_match(transcript);
    let doc = normalize_for_match(full_lyrics);
    if q.chars().count() < 4 || doc.chars().count() < 4 {
        return 0.0;
    }

    let q_grams = char_trigrams(&q);
    let d_grams = char_trigrams(&doc);
    if q_grams.is_empty() {
        return 0.0;
    }
    let hits = q_grams.iter().filter(|g| d_grams.contains(*g)).count();
    let trigram_recall = hits as f32 / q_grams.len() as f32;

    let is_cjk = has_cjk_or_hangul(transcript) || has_cjk_or_hangul(full_lyrics);
    if is_cjk {
        let q_chars: Vec<char> = q.chars().collect();
        let q_head: String = q_chars.iter().take(32).collect();
        let q_tail: String = if q_chars.len() > 36 {
            q_chars.iter().skip(q_chars.len() - 32).collect()
        } else {
            String::new()
        };
        let mut best_line = 0.0_f32;
        for line in full_lyrics.lines() {
            let nl = normalize_for_match(line);
            if nl.chars().count() >= 4 {
                let mut sim = normalized_levenshtein(&q_head, &nl) as f32;
                if !q_tail.is_empty() {
                    sim = sim.max(normalized_levenshtein(&q_tail, &nl) as f32);
                }
                if sim > best_line {
                    best_line = sim;
                }
            }
        }
        return (trigram_recall * 0.7 + best_line * 0.3).clamp(0.0, 1.0);
    }

    // Space-separated languages (ES/EN): require word-bigram overlap & sliding verse match
    // so generic Spanish 3-letter substrings ("que", "nte", "por") don't falsely match unrelated songs.
    let q_words = normalize_words(transcript);
    let d_words = normalize_words(full_lyrics);
    let word_bigram_recall = if q_words.len() >= 2 && d_words.len() >= 2 {
        let d_bigrams: HashSet<(&str, &str)> = d_words
            .windows(2)
            .map(|w| (w[0].as_str(), w[1].as_str()))
            .collect();
        let q_bigrams: Vec<(&str, &str)> = q_words
            .windows(2)
            .map(|w| (w[0].as_str(), w[1].as_str()))
            .collect();
        let bg_hits = q_bigrams.iter().filter(|bg| d_bigrams.contains(*bg)).count();
        bg_hits as f32 / q_bigrams.len() as f32
    } else {
        trigram_recall
    };

    // Check multiple 5- and 7-word windows across the transcript so spoken intros don't hide the chorus
    let mut probes: Vec<String> = Vec::new();
    for win in [5_usize, 7_usize] {
        if q_words.len() >= win {
            let step = (q_words.len() / 6).max(2);
            for i in (0..=q_words.len() - win).step_by(step) {
                probes.push(q_words[i..i + win].concat());
            }
            probes.push(q_words[q_words.len() - win..].concat());
        }
    }
    if probes.is_empty() {
        probes.push(q.chars().take(36).collect());
    }

    let mut best_line = 0.0_f32;
    for line in full_lyrics.lines() {
        let nl = normalize_for_match(line);
        if nl.chars().count() >= 6 {
            for p in &probes {
                let sim = normalized_levenshtein(p, &nl) as f32;
                if sim > best_line {
                    best_line = sim;
                }
            }
        }
    }

    (trigram_recall * 0.30 + word_bigram_recall * 0.45 + best_line * 0.25).clamp(0.0, 1.0)
}

fn normalize_words(s: &str) -> Vec<String> {
    s.split_whitespace()
        .map(normalize_for_match)
        .filter(|w| !w.is_empty())
        .collect()
}

fn normalize_for_match(s: &str) -> String {
    s.chars()
        .filter(|c| c.is_alphanumeric())
        .flat_map(|c| {
            // Fold Japanese Katakana (ァ..ヶ) into Hiragana (ぁ..ゖ) so stylized katakana lyrics
            // match hiragana transcripts identically without false positives.
            let mapped = if matches!(c as u32, 0x30A1..=0x30F6) {
                char::from_u32(c as u32 - 0x60).unwrap_or(c)
            } else {
                c
            };
            mapped.to_lowercase()
        })
        .collect()
}

fn char_trigrams(s: &str) -> HashSet<String> {
    let chars: Vec<char> = s.chars().collect();
    if chars.len() < 3 {
        return HashSet::from([s.to_string()]);
    }
    chars.windows(3).map(|w| w.iter().collect()).collect()
}

fn strip_lrc_timestamps(lrc: &str) -> String {
    lrc.lines()
        .map(|line| {
            let mut rest = line.trim();
            while rest.starts_with('[')
                && let Some(end) = rest.find(']')
            {
                rest = rest[end + 1..].trim();
            }
            rest
        })
        .collect::<Vec<_>>()
        .join("\n")
}

fn url_encode(s: &str) -> String {
    let mut out = String::with_capacity(s.len() * 2);
    for b in s.bytes() {
        match b {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'~' => {
                out.push(b as char);
            }
            b' ' => out.push('+'),
            _ => out.push_str(&format!("%{b:02X}")),
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn trigram_similarity_matches_japanese_and_korean() {
        let lyrics = "沈むように溶けてゆくように\n二人だけの空が広がる夜に\nさよならだけだった";
        let heard = "沈むように溶けてゆくように 二人だけの空";
        let score = lyric_similarity(heard, lyrics);
        assert!(score > 0.65, "expected high match, got {score}");

        let ko_lyrics = "너의 그 한 마디 말도 그 웃음도\n나에겐 커다란 의미";
        let ko_heard = "너의 그 한마디 말도 그 웃음도";
        assert!(lyric_similarity(ko_heard, ko_lyrics) > 0.60);
    }

    #[test]
    fn purifies_ascii_countins_from_japanese_lyrics() {
        let mixed = "One two three four ほにゃらら 唱えろ ブリキノダンス";
        let pure = purify_for_cjk_queries(mixed);
        assert_eq!(pure, "ほにゃらら 唱えろ ブリキノダンス");
        assert!(cjk_or_hangul_ratio(mixed) >= 0.25);
    }

    #[test]
    fn filters_genius_editorial_interviews() {
        assert!(is_editorial_genius_entry(
            "[インタビュー] 世界を魅了し続けるTravis Japan が、最新作のリリースと音楽について語ります。",
            "Genius Japan"
        ));
        assert!(is_editorial_genius_entry(
            "[MUSIC DECIPHER] Number_i – GOD-i (EP) 全曲読み解き",
            "BiBi_k"
        ));
        assert!(!is_editorial_genius_entry("フライデー・ナイト", "なとり"));
    }

    #[test]
    fn extracts_uta_containers_strips_furigana_and_evaluates_multiline_chunks() {
        let utaten_html = r#"<html><body><nav>メニュー</nav>
            <div class="hiragana"><span class="ruby"><span class="rb">無敵</span><span class="rt">むてき</span></span>の笑顔で荒らすメディア<br/>
            <span class="ruby"><span class="rb">完璧</span><span class="rt">かんぺき</span></span>で嘘つきな君は</div>
            <footer>広告</footer></body></html>"#;
        let extracted = extract_lyric_text_from_html(utaten_html);
        assert_eq!(extracted, "無敵の笑顔で荒らすメディア\n完璧で嘘つきな君は");

        // Chatter line 1 + actual chorus line 2 should still score high and prioritize chorus queries
        let multi = "姿勢がさ やっぱアグラが一番 弾きやすいよね\n無敵の笑顔で荒らすメディア 完璧で嘘つきな君は";
        assert!(lyric_similarity(multi, &extracted) >= 0.70);
        let q = build_multi_chunk_queries(multi, false);
        assert!(q[0].contains("無敵の笑顔"), "expected chorus query first, got {q:?}");
    }

    #[test]
    fn parses_yahoo_jp_anchor_urls_and_unwraps_redirects() {
        let yahoo_html = r#"<html><body>
            <a href="https://rd.yahoo.co.jp/rss/l/websearch/RU=https%3A%2F%2Fwww.uta-net.com%2Fsong%2F393014%2F/RK=2/">
                <h3 class="sw-Card__title"><span>コレサワ ずっと1番にしてね 歌詞 - 歌ネット</span></h3>
            </a>
        </body></html>"#;
        let hits = parse_yahoo_jp_hits(yahoo_html);
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].url, "https://www.uta-net.com/song/393014/");
    }

    #[test]
    fn spanish_word_windows_and_bigram_similarity_disambiguate_coqueta() {
        let heard = "¿Por qué empiezo tarde? Besando y viendo a las estrellas pregunté si en algún lugar esto se estaría repitiendo Si es que en otro mundo tal vez nos ganó el deseo O si solo fuimos un error del universo Coqueta, si me quieres solo di la neta";
        let queries = build_search_queries(heard, true);
        assert!(
            queries.iter().all(|q| !q.ends_with("tamb") && !q.ends_with("co")),
            "expected whole words only, got {queries:?}"
        );
        assert!(
            queries.iter().any(|q| q.contains("Coqueta") || q.contains("neta")),
            "expected chorus phrase in {queries:?}"
        );

        let coqueta = "Pensando y viendo las estrellas, pregunté\nSi en algún lugar esto se estaría repitiendo\nSi es que en otro mundo tal vez nos ganó el deseo\nO si solo fuimos un error del universo\nCoqueta, si me quieres, solo di la neta";
        let te_bote = "Paso muchas noches pensándote\nYo no sé ni cómo ni cuándo fue\nBebé, yo te boté y te boté\nTe di banda y te solté, yo te solté";
        let sim_coqueta = lyric_similarity(heard, coqueta);
        let sim_te_bote = lyric_similarity(heard, te_bote);
        assert!(sim_coqueta > 0.70, "expected high match for Coqueta, got {sim_coqueta}");
        assert!(sim_te_bote < 0.25, "expected low match for Te Bote, got {sim_te_bote}");
    }

    #[test]
    fn strips_genius_romanized_suffixes_and_builds_browser_url() {
        assert_eq!(
            strip_genius_annotations("夜に駆ける (Yoru Ni Kakeru) (Romanized)"),
            "夜に駆ける (Yoru Ni Kakeru)"
        );
        let url = build_browser_search_url("沈むように溶けてゆくように", "ja");
        assert!(url.starts_with("https://www.google.com/search?q="));
        assert!(url.contains("%E6%AD%8C%E8%A9%9E")); // 歌詞
    }

    #[test]
    fn skips_retranslating_already_annotated_titles() {
        assert!(needs_title_translation("プロポーズ"));
        assert!(needs_title_translation("なとり"));
        assert!(!needs_title_translation("Propose (プロポーズ)"));
        assert!(!needs_title_translation("平行線 (Parallel Line / Heikousen)"));
        assert!(!needs_title_translation("COQUETA"));
        assert_eq!(
            format_english_preferred_title("ブリキノダンス (Buriki no Dance)"),
            "Buriki no Dance (ブリキノダンス)"
        );
        assert_eq!(
            format_english_preferred_title("恋におちたら (feat. sorane & ☆Taku Takahashi)"),
            "恋におちたら (feat. sorane & ☆Taku Takahashi)"
        );
        assert_eq!(format_english_preferred_artist("ハチ (HACHI)"), "HACHI");
    }

    #[test]
    fn folds_katakana_to_hiragana_in_lyric_similarity() {
        let official = "心配してくれるのはアリガト\nアナタはトテモ いいセンパイ\n泣けるほどハードにきたえて";
        let heard = "心配してくれるのはありがとう あなたはとてもいい先輩 泣けるほどハードに鍛えて";
        assert!(lyric_similarity(heard, official) > 0.55);
    }

    #[test]
    fn parses_yahoo_jp_titles_and_vocadb_romaji_metadata() {
        let html = r#"
            <html><head><style>.sw-Card__titleCaption{margin:0}.sw-Card__title{color:#000}</style></head>
            <body>
            <h3 class="sw-Card__title"><span>試聴</span></h3>
            <h3 class="sw-Card__title"><span>懺悔参り 歌詞 羽生まゐご feat. v flower ふりがな付 - うたてん</span></h3>
            <h3 class="sw-Card__title"><span>羽生まゐご 懺悔参り 歌詞 - 歌ネット</span></h3>
            <h3 class="sw-Card__title"><span>懺悔参り / flower - YouTube</span></h3>
            <h3 class="sw-Card__title"><span>【MMD】ブリキノダンス 歌詞 - ニコニコ動画</span></h3>
            </body></html>
        "#;
        let parsed = parse_yahoo_jp_titles(html);
        assert_eq!(parsed[0], ("懺悔参り".to_string(), "羽生まゐご feat. v flower".to_string()));
        assert_eq!(parsed[1].0, "羽生まゐご 懺悔参り".to_string());
        assert_eq!(parsed[2].0, "ブリキノダンス".to_string());

        let voca_item = serde_json::json!({
            "name": "懺悔参り",
            "artistString": "羽生まゐご feat. v flower",
            "names": [
                { "language": "Japanese", "value": "懺悔参り" },
                { "language": "Romaji", "value": "Zange Mairi" },
                { "language": "English", "value": "Repentance Pilgrimage" }
            ],
            "artists": [
                {
                    "categories": "Producer",
                    "name": "羽生まゐご",
                    "artist": { "additionalNames": "Hanyuu Maigo, 羽生迷子" }
                },
                {
                    "categories": "Vocalist",
                    "name": "v flower",
                    "artist": { "additionalNames": "flower" }
                }
            ]
        });
        let (title_en, artist_en) = extract_vocadb_english_names(&voca_item);
        assert_eq!(title_en.as_deref(), Some("Zange Mairi (懺悔参り)"));
        assert_eq!(artist_en.as_deref(), Some("Hanyuu Maigo / v flower"));
    }

    #[test]
    fn genius_rank_nine_unverified_candidates_are_capped_below_match_threshold() {
        let mut cands: Vec<TrackCandidate> = (0..12)
            .map(|i| TrackCandidate {
                title: format!("Unrelated Genius Hit #{i}"),
                artist: "Someone".to_string(),
                album: None,
                score: if i >= 8 { 0.52 } else { 0.40 },
                source: "Genius".to_string(),
                snippet: String::new(),
            })
            .collect();

        // Simulate empty/non-matching lyric query (no network match: use short 1-char basis)
        verify_and_cap_genius_candidates(&mut cands, "z");
        for c in &cands {
            assert!(
                c.score <= 0.49,
                "unverified Genius hit {} scored {} (> 0.49!)",
                c.title,
                c.score
            );
        }
    }

    #[test]
    fn parses_searxng_and_llm_json_safely() {
        let searx_json = r#"{
            "query": "yoasobi idol",
            "results": [
                {
                    "title": "YOASOBI アイドル 歌詞 - 歌ネット",
                    "url": "https://www.uta-net.com/song/335761/",
                    "content": "無敵の笑顔で荒らすメディア",
                    "engine": "google cse"
                },
                {
                    "title": "",
                    "url": "https://invalid.example"
                }
            ]
        }"#;
        let hits = parse_searxng_json(searx_json).expect("searxng json should parse");
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].engine, "google cse");
        assert!(hits[0].title.contains("アイドル"));

        let wrapped_llm = "Thinking...\n```json\n{\"title\": \"Zange Mairi\", \"artist\": \"Hanyuu Maigo\"}\n```";
        assert_eq!(
            parse_llm_title_artist_json(wrapped_llm),
            Some(("Zange Mairi".to_string(), "Hanyuu Maigo".to_string()))
        );
        assert_eq!(
            parse_llm_title_artist_json(r#"{"title":"unknown","artist":""}"#),
            None
        );
    }

    #[test]
    fn guards_short_countins_and_cleans_tunecore_headings() {
        assert!(!has_substantial_lyrics(&clean_transcript("1 2 3 4")));
        assert!(!has_substantial_lyrics(&clean_transcript("*music* *applause*")));
        assert!(has_substantial_lyrics("沈むように溶けてゆくように"));

        let parsed = clean_web_result_to_song("歌詞 | 月が綺麗ねと言われたい！ by 柿崎ユウタ | TuneCore Japan");
        assert_eq!(
            parsed,
            Some(("月が綺麗ねと言われたい！".to_string(), "柿崎ユウタ".to_string()))
        );
        assert_eq!(
            clean_web_result_to_song("七月八日／the GazettE 歌詞 - 歌詞検索J-Lyric.net"),
            Some(("七月八日".to_string(), "the GazettE".to_string()))
        );
    }

    #[test]
    fn enforces_stricter_genius_threshold_on_short_snippets_and_filters_named_covers() {
        assert!((min_genius_lrc_similarity("なっちゃった ありがとう この機能すごいよな") - 0.44).abs() < 1e-6);
        assert!((min_genius_lrc_similarity(&"あ".repeat(40)) - 0.32).abs() < 1e-6);
        assert!((min_genius_lrc_similarity("short english phrase") - 0.44).abs() < 1e-6);

        assert!(is_cover_or_karaoke_track("不可幸力(りぶcover)"));
        assert!(is_cover_or_karaoke_track("夜に駆ける [歌ってみた]"));
        assert!(!is_cover_or_karaoke_track("不可幸力"));
    }

    #[test]
    fn parses_jp_quoted_youtube_titles_and_prioritizes_lyric_searxng_hits() {
        assert_eq!(
            clean_web_result_to_song("コレサワ「君とぬいぐるみ」Music Video"),
            Some(("君とぬいぐるみ".to_string(), "コレサワ".to_string()))
        );
        assert_eq!(
            clean_web_result_to_song("歌ってみた 稲葉浩志「マイミライ」ショートver."),
            Some(("マイミライ".to_string(), "稲葉浩志".to_string()))
        );

        let payload = r#"{
            "results": [
                {"title": "broken", "url": "http:///go/v1/abc", "engine": "brave"},
                {"title": "Roblox", "url": "https://www.roblox.com/", "engine": "bing"},
                {"title": "7月8日 歌詞", "url": "https://utaten.com/lyric/jb20710032/", "engine": "yahoo"}
            ],
            "unresponsive_engines": [["google cse", "Suspended"]]
        }"#;
        let (hits, unresp) = parse_searxng_payload(payload).expect("payload should parse");
        assert!(unresp);
        assert_eq!(hits.len(), 2);
        assert_eq!(hits[0].engine, "yahoo");
        assert!(hits[0].url.contains("utaten.com"));

        let cjk_queries = build_search_queries(
            "かきものように思えるよ 別々の道歩いてるけど まだ少し君の方を向いてしまうよ あの頃みたいに戻りたいなんて",
            false,
        );
        assert!(
            cjk_queries
                .iter()
                .any(|q| q.contains("別々の道歩いてるけど") && !q.contains("かきものように")),
            "expected clean middle CJK clause query, got {cjk_queries:?}"
        );
    }

    #[test]
    #[ignore]
    fn live_zange_mairi_web_rescue() {
        let heard = "癒しないさ 子供騙しおまじない 逆さの地蔵 神様も神様も 夜は寂しいか いさ 状況とて変わらないような 願わくば";
        let (cands, status) = identify_from_lyrics(heard, "ja", true, false, "qwen3.5:9b");
        println!("STATUS: {status:?}");
        for c in &cands {
            println!("CAND: {:.2} | {} - {} [{}]", c.score, c.title, c.artist, c.source);
        }
        let top = cands.first().expect("expected Zange Mairi match");
        assert!(top.title.contains("懺悔参り"), "got {:?}", top);
        assert!(top.score >= 0.70, "expected >= 0.70, got {}", top.score);
        let (t_en, a_en) =
            translate_song_metadata(&top.title, &top.artist, "ja", false, "", "qwen3.5:9b");
        println!("ENGLISH: {t_en} - {a_en}");
        assert!(t_en.contains("Zange Mairi"), "got {t_en}");
        assert!(a_en.contains("Hanyuu Maigo"), "got {a_en}");
    }
}
