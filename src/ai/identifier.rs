use crate::models::repertoire_path;
use crate::types::{IdStatus, TrackCandidate};
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
use std::fs;
use strsim::normalized_levenshtein;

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

/// Clean Whisper transcript by stripping music markers, timestamps, and bracketed cues.
pub fn clean_transcript(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    let mut in_brackets = false;
    for ch in raw.chars() {
        match ch {
            '[' | '(' | '（' | '【' => in_brackets = true,
            ']' | ')' | '）' | '】' => in_brackets = false,
            '♪' | '♫' | '♬' | '★' | '☆' => {}
            _ if !in_brackets => out.push(ch),
            _ => {}
        }
    }
    out.split_whitespace().collect::<Vec<_>>().join(" ")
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

/// Identify a song from transcribed live vocals using:
/// 1) Local Repertoire cache
/// 2) LRCLIB (with short multi-window fragments)
/// 3) Genius public lyric search + iTunes official metadata normalization
/// 4) Optional local Ollama refiner
pub fn identify_from_lyrics(
    transcript: &str,
    detected_lang: &str,
    use_online: bool,
    use_ollama: bool,
    ollama_model: &str,
) -> (Vec<TrackCandidate>, IdStatus) {
    let cleaned = clean_transcript(transcript);
    if cleaned.chars().count() < 5 {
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

    let mut candidates = match_local_repertoire(match_basis);

    if use_online {
        let use_word_windows = !is_cjk_dominant && !has_cjk_or_hangul(match_basis);
        let queries = build_search_queries(match_basis, use_word_windows);
        for query in &queries {
            if let Ok(mut lrclib_hits) = query_lrclib(query, match_basis) {
                candidates.append(&mut lrclib_hits);
            }
        }

        // Also query Genius lyric search (catches J-Pop / K-Pop / anime / Vocaloid / Latin missing in LRCLIB)
        let mut genius_votes: HashMap<(String, String), (usize, TrackCandidate)> = HashMap::new();
        let mut seq = 0_usize;
        for query in queries.iter().take(6) {
            if let Ok(hits) = query_genius_lyrics(query) {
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

        let mut ranked_genius: Vec<(usize, TrackCandidate)> = genius_votes.into_values().collect();
        ranked_genius.sort_by(|a, b| b.1.score.total_cmp(&a.1.score).then_with(|| a.0.cmp(&b.0)));
        let mut genius_list: Vec<TrackCandidate> = ranked_genius.into_iter().map(|(_, c)| c).collect();

        // Cross-verify top Genius candidates against LRCLIB full lyrics when available
        // so false-positive cyphers/articles get demoted and same-artist tracks are separated.
        for cand in genius_list.iter_mut().take(8) {
            match verify_candidate_with_lrclib(&cand.title, &cand.artist, match_basis) {
                Ok(Some((lrc_sim, matched_artist))) if lrc_sim >= 0.32 => {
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
                    // Unverified by LRCLIB: keep as LowConfidence so Ollama (if enabled) can double-check
                    cand.score = cand.score.min(0.49);
                }
            }
        }
        genius_list.sort_by(|a, b| b.score.total_cmp(&a.score));

        // Normalize top Genius hit via iTunes Search API when available, preserving any
        // international/English title annotation Genius already found (e.g. `プロポーズ (Propose)`).
        if let Some(top_g) = genius_list.first_mut()
            && let Ok(Some((official_title, official_artist, album))) =
                query_itunes_normalize(&top_g.title, &top_g.artist, detected_lang, is_cjk_dominant)
        {
            if !needs_title_translation(&official_title) || needs_title_translation(&top_g.title) {
                top_g.title = official_title;
            }
            if !needs_title_translation(&official_artist) || needs_title_translation(&top_g.artist) {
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

    // Deduplicate by lowercase (title, artist), keeping highest score
    let mut dedup = deduplicate_candidates(candidates);

    // Level 2 rescue for underground / Vocaloid / Utaite / indie Japanese songs missing in
    // Genius/LRCLIB/iTunes: discover title via Yahoo JP lyric web search and verify via VocaDB/UtaiteDB/LRCLIB.
    let top_before_web = dedup.first().map(|c| c.score).unwrap_or(0.0);
    if use_online && is_cjk_dominant && top_before_web < 0.50 {
        let web_hits = search_japanese_web_fallback(match_basis);
        if !web_hits.is_empty() {
            dedup.extend(web_hits);
            dedup = deduplicate_candidates(dedup);
        }
    }

    // Optional Ollama fallback/refiner if verified online sources returned weak or empty matches.
    // Note: iTunes metadata alone does NOT verify lyrics, so unverified Ollama guesses stay < 0.50.
    let top_score = dedup.first().map(|c| c.score).unwrap_or(0.0);
    if use_ollama
        && top_score < 0.50
        && let Ok(Some((llm_title, llm_artist))) =
            query_ollama_song_guess(match_basis, detected_lang, ollama_model)
    {
        let mut ollama_verified = false;
        if use_online
            && let Ok(mut verified) =
                query_lrclib(&format!("{llm_title} {llm_artist}"), match_basis)
        {
            for v in &mut verified {
                v.source = "Ollama+LRCLIB".to_string();
                v.score = (v.score + 0.12).min(0.95);
                if v.score >= 0.50 {
                    ollama_verified = true;
                }
            }
            dedup.extend(verified);
        }
        if use_online
            && !ollama_verified
            && let Ok(voca_hits) =
                query_vocadb_candidates("https://vocadb.net", "VocaDB", &llm_title, match_basis)
        {
            for mut v in voca_hits {
                if v.score >= 0.50 {
                    v.source = format!("Ollama ({ollama_model})+VocaDB");
                    ollama_verified = true;
                }
                dedup.push(v);
            }
        }
        if !ollama_verified {
            if use_online
                && let Ok(Some((it_title, it_artist, album))) =
                    query_itunes_normalize(&llm_title, &llm_artist, detected_lang, is_cjk_dominant)
            {
                dedup.push(TrackCandidate {
                    title: it_title,
                    artist: it_artist,
                    album,
                    score: 0.42,
                    source: format!("Ollama ({ollama_model})+iTunes (unverified)"),
                    snippet: match_basis.chars().take(120).collect(),
                });
            } else {
                dedup.push(TrackCandidate {
                    title: llm_title,
                    artist: llm_artist,
                    album: None,
                    score: 0.35,
                    source: format!("Ollama ({ollama_model}) (unverified)"),
                    snippet: match_basis.chars().take(120).collect(),
                });
            }
        }
        dedup = deduplicate_candidates(dedup);
    }

    dedup.truncate(6);
    let status = match dedup.first().map(|c| c.score) {
        Some(s) if s >= 0.50 => IdStatus::Matched,
        Some(_) => IdStatus::LowConfidence,
        None => IdStatus::Unidentified,
    };

    (dedup, status)
}

/// Fallback: try identifying a song from the streamer's spoken intro right before singing starts.
pub fn identify_from_spoken_intro(
    spoken_intro: &str,
    detected_lang: &str,
    use_online: bool,
    use_ollama: bool,
    ollama_model: &str,
) -> (Vec<TrackCandidate>, IdStatus) {
    let cleaned = clean_transcript(spoken_intro);
    if cleaned.chars().count() < 4 {
        return (Vec::new(), IdStatus::Unidentified);
    }
    let mut candidates = Vec::new();

    if use_ollama
        && let Ok(Some((t, a))) = query_ollama_intro_guess(&cleaned, detected_lang, ollama_model)
    {
        if use_online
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

    if use_online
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
    ureq::Agent::config_builder()
        .timeout_global(Some(std::time::Duration::from_secs(timeout_secs)))
        .build()
        .into()
}

fn query_lrclib(query: &str, full_transcript: &str) -> Result<Vec<TrackCandidate>, String> {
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
        let score = lyric_similarity(full_transcript, &lyrics_raw);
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
            let score = (base_score - rank as f32 * 0.08).max(0.35);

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
        "cover by",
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

fn query_ollama_song_guess(
    lyrics: &str,
    lang: &str,
    model: &str,
) -> Result<Option<(String, String)>, String> {
    let prompt = format!(
        "These lyrics were transcribed from a live singing stream (language: {lang}, so there may be small phonetic errors). Identify the song title and artist. Reply strictly as JSON: {{\"title\":\"...\",\"artist\":\"...\"}}\n\nLyrics:\n{lyrics}"
    );
    run_ollama_json(&prompt, model)
}

fn query_ollama_intro_guess(
    spoken: &str,
    lang: &str,
    model: &str,
) -> Result<Option<(String, String)>, String> {
    let prompt = format!(
        "A streamer spoke right before starting a song (language: {lang}). Extract the song title and artist if she announced it; otherwise reply empty strings. Strictly JSON: {{\"title\":\"...\",\"artist\":\"...\"}}\n\nSpeech:\n{spoken}"
    );
    run_ollama_json(&prompt, model)
}

fn run_ollama_json(prompt: &str, model: &str) -> Result<Option<(String, String)>, String> {
    let payload = serde_json::json!({
        "model": model,
        "prompt": prompt,
        "stream": false,
        "format": "json"
    });

    let body = http_agent(30)
        .post("http://127.0.0.1:11434/api/generate")
        .send_json(&payload)
        .map_err(|e| format!("Ollama unreachable: {e}"))?
        .body_mut()
        .read_to_string()
        .map_err(|e| format!("Ollama read error: {e}"))?;

    let root: serde_json::Value =
        serde_json::from_str(&body).map_err(|e| format!("Ollama JSON error: {e}"))?;
    let resp_text = root["response"].as_str().unwrap_or("");
    if let Ok(parsed) = serde_json::from_str::<serde_json::Value>(resp_text)
        && let (Some(t), Some(a)) = (parsed["title"].as_str(), parsed["artist"].as_str())
        && !t.trim().is_empty()
    {
        return Ok(Some((t.trim().to_string(), a.trim().to_string())));
    }
    Ok(None)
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
    if inside_ascii >= 3 && !has_cjk_or_hangul(inside) && has_cjk_or_hangul(&outside) {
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

/// Level 2 web rescue for underground/Vocaloid/Utaite Japanese songs:
/// 1) Query Yahoo Japan with transcribed lyric phrases + `歌詞`
/// 2) Extract clean song titles from result headings
/// 3) Verify lyrics & metadata via VocaDB, UtaiteDB, and LRCLIB
fn search_japanese_web_fallback(match_basis: &str) -> Vec<TrackCandidate> {
    let hooks = build_search_queries(match_basis, false);
    let mut seen_titles: Vec<String> = Vec::new();
    let mut out = Vec::new();

    for hook in hooks.iter().take(3) {
        let Ok(found) = query_yahoo_jp_titles(hook) else {
            continue;
        };
        let mut found_verified = false;
        for (title, hint_artist) in found.into_iter().take(5) {
            if seen_titles.iter().any(|t| t.eq_ignore_ascii_case(&title)) {
                continue;
            }
            seen_titles.push(title.clone());

            for (host, label) in [
                ("https://vocadb.net", "VocaDB"),
                ("https://utaitedb.net", "UtaiteDB"),
            ] {
                if let Ok(hits) = query_vocadb_candidates(host, label, &title, match_basis) {
                    for h in hits {
                        if h.score >= 0.50 {
                            found_verified = true;
                        }
                        out.push(h);
                    }
                }
                if found_verified {
                    break;
                }
            }

            if !found_verified
                && let Ok(mut lrc_hits) = query_lrclib(&title, match_basis)
            {
                for h in &mut lrc_hits {
                    if h.score >= 0.50 {
                        found_verified = true;
                    }
                    h.source = "Yahoo JP + LRCLIB".to_string();
                }
                out.extend(lrc_hits);
            }

            if !found_verified && out.is_empty() && !title.trim().is_empty() {
                out.push(TrackCandidate {
                    title,
                    artist: hint_artist,
                    album: None,
                    score: 0.44,
                    source: "Yahoo JP (Web)".to_string(),
                    snippet: match_basis.chars().take(120).collect(),
                });
            }
            if found_verified {
                return out;
            }
        }
    }
    out
}

fn query_yahoo_jp_titles(lyric_hook: &str) -> Result<Vec<(String, String)>, String> {
    let url = format!(
        "https://search.yahoo.co.jp/search?p={}",
        url_encode(&format!("{lyric_hook} 歌詞"))
    );
    let html = http_agent(8)
        .get(&url)
        .header(
            "User-Agent",
            "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 Chrome/128.0 Safari/537.36",
        )
        .header("Accept-Language", "ja,en;q=0.9")
        .call()
        .map_err(|e| format!("Yahoo JP request failed: {e}"))?
        .body_mut()
        .read_to_string()
        .map_err(|e| format!("Yahoo JP read failed: {e}"))?;

    Ok(parse_yahoo_jp_titles(&html))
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
    {
        return None;
    }

    // Remove common Japanese video/lyrics site suffixes
    for suffix in [
        " - YouTube",
        " - ニコニコ動画",
        "_哔哩哔哩",
        " - 歌ネット",
        " - うたてん",
        " - UtaTen",
        " - 歌詞タイム",
        " - 初音ミク Wiki - atwiki（アットウィキ）",
        " - 初音ミク Wiki",
        " - Vocaloid Lyrics Wiki - Miraheze",
        " - Vocaloid Lyrics Wiki",
        "ふりがな付",
        "の歌詞",
        " 歌詞",
        "歌詞",
    ] {
        if let Some(stripped) = s.strip_suffix(suffix) {
            s = stripped.trim().to_string();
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
    } else if let Some((l, r)) = s.split_once(" | ") {
        let clean_l = l.trim().trim_end_matches("の歌詞").trim().to_string();
        (clean_l, r.trim().to_string())
    } else if let Some((l, r)) = s.split_once(" / ") {
        (l.trim().to_string(), r.trim().to_string())
    } else if let Some((l, r)) = s.split_once("／") {
        (l.trim().to_string(), r.trim().to_string())
    } else if let Some((l, r)) = s.split_once(" - ") {
        (l.trim().to_string(), r.trim().to_string())
    } else {
        (s.trim().to_string(), String::new())
    };

    if title.chars().count() < 2 || title.chars().count() > 60 {
        return None;
    }
    Some((title, artist))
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
        let latin_title = !needs_title_translation(track)
            && track.chars().filter(|c| c.is_ascii_alphabetic()).count() >= 3;
        let latin_artist = !it_artist.is_empty()
            && !needs_title_translation(it_artist)
            && it_artist.chars().filter(|c| c.is_ascii_alphabetic()).count() >= 2;
        if !latin_title && !latin_artist {
            continue;
        }
        let t_out = latin_title.then(|| {
            if has_cjk_or_hangul(&clean_t) {
                format!("{track} ({clean_t})")
            } else {
                track.to_string()
            }
        });
        let a_out = latin_artist.then(|| it_artist.to_string());
        return Some((t_out, a_out));
    }
    None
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
            "Provide the official English or well-known romaji YouTube title for this Japanese/Korean song, and the romanized artist name. Reply strictly as JSON: {{\"title\":\"...\",\"artist\":\"...\"}}\nOriginal title: {out_title}\nOriginal artist: {out_artist}"
        );
        if let Ok(Some((llm_t, llm_a))) = run_ollama_json(&prompt, ollama_model) {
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

/// Compare short live-sung transcript against full song lyrics using character trigram
/// containment (works across Japanese/Korean/English/Spanish without word segmentation)
/// plus best sliding-window Levenshtein similarity.
pub fn lyric_similarity(transcript: &str, full_lyrics: &str) -> f32 {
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
        let q_head: String = q.chars().take(36).collect();
        let mut best_line = 0.0_f32;
        for line in full_lyrics.lines() {
            let nl = normalize_for_match(line);
            if nl.chars().count() >= 4 {
                let sim = normalized_levenshtein(&q_head, &nl) as f32;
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
        .flat_map(|c| c.to_lowercase())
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
        assert!(!is_editorial_genius_entry("フライデー・ナイト", "なとり"));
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
        assert_eq!(format_english_preferred_artist("ハチ (HACHI)"), "HACHI");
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
    #[ignore]
    fn live_zange_mairi_web_rescue() {
        let heard = "癒しないさ 子供騙しおまじない 逆さの地蔵 神様も神様も 夜は寂しいか いさ 状況とて変わらないような 願わくば";
        let (cands, status) = identify_from_lyrics(heard, "ja", true, false, "qwen2.5:14b");
        println!("STATUS: {status:?}");
        for c in &cands {
            println!("CAND: {:.2} | {} - {} [{}]", c.score, c.title, c.artist, c.source);
        }
        let top = cands.first().expect("expected Zange Mairi match");
        assert!(top.title.contains("懺悔参り"), "got {:?}", top);
        assert!(top.score >= 0.70, "expected >= 0.70, got {}", top.score);
        let (t_en, a_en) = translate_song_metadata(&top.title, &top.artist, "ja", false, "qwen2.5:14b");
        println!("ENGLISH: {t_en} - {a_en}");
        assert!(t_en.contains("Zange Mairi"), "got {t_en}");
        assert!(a_en.contains("Hanyuu Maigo"), "got {a_en}");
    }
}
