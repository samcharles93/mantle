//! Canvas MRoPE position assignment for MiniCPM-o prompts.
//!
//! The position layout is derived after tokenization, from the image bounds
//! recorded while expanding the prompt. Each image occupies a canvas tile: the
//! thumbnail is sampled across the canvas and each slice keeps its own block
//! offset. Text positions advance a single cursor, images advance it by the
//! canvas extent rather than their token count, and slice row separators take
//! the right edge of the row that just ended.

use crate::multimodal::MiniCpmoSyntax;

/// One image group on the canvas: a thumbnail and its optional row-major slices.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CanvasImage {
    /// Token span `[start, end)` of the thumbnail's `<unk>` run.
    pub source_start: usize,
    pub source_end: usize,
    /// Patch-grid dimensions `(height_patches, width_patches)` of the thumbnail.
    pub target: (usize, usize),
    /// Row-major slice spans with their `(height_patches, width_patches)` grids.
    pub slices: Vec<(usize, usize, (usize, usize))>,
    /// `(cols, rows)` when the image was sliced, `None` otherwise.
    pub slice_grid: Option<(usize, usize)>,
}

/// Splits a patch-grid `(height, width)` into the `n_tokens` LLM tokens of a
/// canvas tile, matching the reference `compute_llm_grid`.
pub fn compute_llm_grid(
    n_tokens: usize,
    vision_grid_height: usize,
    vision_grid_width: usize,
) -> (usize, usize) {
    if n_tokens == 0 || vision_grid_height == 0 || vision_grid_width == 0 {
        return (0, 0);
    }
    let vit_total = vision_grid_height * vision_grid_width;
    if vit_total == n_tokens {
        return (vision_grid_height, vision_grid_width);
    }
    if vit_total < n_tokens {
        return (0, 0);
    }
    let factor = ((vit_total as f64 / n_tokens as f64).sqrt()).round_ties_even() as usize;
    if factor > 0
        && vision_grid_height.is_multiple_of(factor)
        && vision_grid_width.is_multiple_of(factor)
    {
        let height = vision_grid_height / factor;
        let width = vision_grid_width / factor;
        if height * width == n_tokens {
            return (height, width);
        }
    }
    let ratio = vision_grid_height as f64 / vision_grid_width as f64;
    let width = ((n_tokens as f64 / ratio).sqrt())
        .round_ties_even()
        .max(1.0) as usize;
    let height = n_tokens / width;
    if height * width == n_tokens && height > 0 {
        return (height, width);
    }
    (0, 0)
}

/// Indices matching `torch.linspace(start, end, steps).round().long()`.
fn linspace_round(start: usize, end: usize, steps: usize) -> Vec<usize> {
    if steps == 0 {
        return Vec::new();
    }
    if steps == 1 {
        return vec![start];
    }
    let steps_minus_one = (steps - 1) as f64;
    (0..steps)
        .map(|index| {
            let value = start as f64 + (end as f64 - start as f64) * index as f64 / steps_minus_one;
            value.round_ties_even() as usize
        })
        .collect()
}

fn is_structural(id: i32, syntax: &MiniCpmoSyntax) -> bool {
    id == syntax.image || id == syntax.image_end || id == syntax.slice || id == syntax.slice_end
}

fn advance_past_structural(
    tokens: &[i32],
    structural_ids: &[i32],
    mut at: usize,
    limit: usize,
) -> usize {
    while at < limit && structural_ids.contains(&tokens[at]) {
        at += 1;
    }
    at.min(limit)
}

fn visual_end(image: &CanvasImage) -> usize {
    image
        .slices
        .last()
        .map_or(image.source_end, |&(_, end, _)| end)
}

/// Infers `(cols, rows)` from the row-major slice gaps: neighbours separated by
/// more than the two delimiter tokens belong to different rows.
fn slice_grid_columns(slices: &[(usize, usize, (usize, usize))]) -> (usize, usize) {
    let mut cols = slices.len();
    if let Some(index) = slices
        .windows(2)
        .position(|pair| pair[1].0.saturating_sub(pair[0].1) > 2)
    {
        cols = index + 1;
    }
    let mut rows = slices.len().checked_div(cols).unwrap_or(1);
    if rows * cols != slices.len() {
        rows = 1;
        cols = slices.len();
    }
    (cols, rows)
}

fn tight_gap(
    previous: &CanvasImage,
    following: &CanvasImage,
    tokens: &[i32],
    syntax: &MiniCpmoSyntax,
    newline_id: Option<i32>,
) -> bool {
    let structural_ids = [
        syntax.image,
        syntax.image_end,
        syntax.slice,
        syntax.slice_end,
    ];
    let end = advance_past_structural(tokens, &structural_ids, visual_end(previous), tokens.len());
    let next_start = following.source_start.saturating_sub(1);
    (end..next_start)
        .all(|index| is_structural(tokens[index], syntax) || Some(tokens[index]) == newline_id)
}

/// Assigns `[T, H, W]` canvas positions to every token.
///
/// Returns the positions, the decode rope delta `global_max + 1 - len`, and,
/// when the prompt carries images, the per-axis decode delta
/// `[last_T + 1 - len, last_H + 1 - len, last_W + 1 - len]`. A prompt with no
/// images keeps plain 1D positions on all three axes and no axis delta.
pub fn assign_canvas_positions(
    tokens: &[i32],
    images: &[CanvasImage],
    syntax: &MiniCpmoSyntax,
    start_pos: usize,
) -> (Vec<[usize; 3]>, isize, Option<[isize; 3]>) {
    assign_canvas_positions_with_newline(tokens, images, syntax, syntax.newline, start_pos)
}

fn assign_canvas_positions_with_newline(
    tokens: &[i32],
    images: &[CanvasImage],
    syntax: &MiniCpmoSyntax,
    newline_id: Option<i32>,
    start_pos: usize,
) -> (Vec<[usize; 3]>, isize, Option<[isize; 3]>) {
    let len = tokens.len();
    if len == 0 {
        return (Vec::new(), 0, None);
    }
    let raw_images: Vec<&CanvasImage> = images
        .iter()
        .filter(|image| image.source_end <= len && image.source_start <= image.source_end)
        .collect();
    if raw_images.is_empty() {
        let positions = (0..len)
            .map(|index| {
                let pos = start_pos + index;
                [pos, pos, pos]
            })
            .collect();
        // `global_max + 1 - len` for a plain 1D run is `start_pos`.
        return (positions, start_pos as isize, None);
    }

    let structural_ids = [
        syntax.image,
        syntax.image_end,
        syntax.slice,
        syntax.slice_end,
    ];
    let mut positions = vec![[0usize; 3]; len];
    let mut pos = start_pos;
    let mut cursor = 0usize;

    enum Group<'a> {
        Single(&'a CanvasImage),
        Video(Vec<&'a CanvasImage>),
    }

    let mut groups: Vec<Group<'_>> = Vec::new();
    let mut group_start_index = 0usize;
    while group_start_index < raw_images.len() {
        let mut frames = vec![raw_images[group_start_index]];
        let mut next_index = group_start_index + 1;
        while next_index < raw_images.len()
            && tight_gap(
                raw_images[next_index - 1],
                raw_images[next_index],
                tokens,
                syntax,
                newline_id,
            )
        {
            frames.push(raw_images[next_index]);
            next_index += 1;
        }
        if frames.len() == 1 {
            groups.push(Group::Single(raw_images[group_start_index]));
        } else {
            groups.push(Group::Video(frames));
        }
        group_start_index = next_index;
    }

    let assign_text = |positions: &mut Vec<[usize; 3]>, from: usize, to: usize, base: usize| {
        for (offset, index) in (from..to).enumerate() {
            let value = base + offset;
            positions[index] = [value, value, value];
        }
    };

    for group in groups {
        match group {
            Group::Single(image) => {
                let t_bs = image.source_start;
                let t_be = image.source_end;
                let group_start = t_bs.saturating_sub(1);
                let mut group_end = visual_end(image);
                group_end = advance_past_structural(tokens, &structural_ids, group_end, len);

                if group_start > cursor {
                    let text_len = group_start - cursor;
                    assign_text(&mut positions, cursor, group_start, pos);
                    pos += text_len;
                }

                let base = pos;
                let halo_lo = base.saturating_sub(1);
                let n_thumb = t_be.saturating_sub(t_bs);
                let (llm_th, llm_tw) = compute_llm_grid(n_thumb, image.target.0, image.target.1);

                let (llm_sh, llm_sw, cols, canvas_h, canvas_w) = if !image.slices.is_empty() {
                    let (cols, rows) = slice_grid_columns(&image.slices);
                    let (s0_start, s0_end, s0_target) = image.slices[0];
                    let (llm_sh, llm_sw) =
                        compute_llm_grid(s0_end.saturating_sub(s0_start), s0_target.0, s0_target.1);
                    (llm_sh, llm_sw, cols, rows * llm_sh, cols * llm_sw)
                } else {
                    (0, 0, 0, llm_th.max(1), llm_tw.max(1))
                };

                for value in &mut positions[group_start..group_end] {
                    *value = [base, base, base];
                }
                positions[group_start][1] = halo_lo;
                positions[group_start][2] = halo_lo;
                if t_be < group_end {
                    positions[t_be][1] = base + canvas_h;
                    positions[t_be][2] = base + canvas_w;
                }

                if llm_th > 0 && llm_tw > 0 && llm_th * llm_tw == n_thumb {
                    let (h_centres, w_centres): (Vec<usize>, Vec<usize>) =
                        if !image.slices.is_empty() && canvas_h > 0 && canvas_w > 0 {
                            (
                                linspace_round(0, canvas_h - 1, llm_th),
                                linspace_round(0, canvas_w - 1, llm_tw),
                            )
                        } else {
                            ((0..llm_th).collect(), (0..llm_tw).collect())
                        };
                    for (ih, &h_centre) in h_centres.iter().enumerate().take(llm_th) {
                        for (iw, &w_centre) in w_centres.iter().enumerate().take(llm_tw) {
                            let index = t_bs + ih * llm_tw + iw;
                            if index < t_be {
                                positions[index] = [base, base + h_centre, base + w_centre];
                            }
                        }
                    }
                } else {
                    for offset in 0..n_thumb {
                        let index = t_bs + offset;
                        if index < t_be {
                            let value = base + offset;
                            positions[index] = [value, value, value];
                        }
                    }
                }

                for (slice_index, &(s_bs, s_be, slice_target)) in image.slices.iter().enumerate() {
                    let n_s = s_be.saturating_sub(s_bs);
                    let (sh, sw) = compute_llm_grid(n_s, slice_target.0, slice_target.1);
                    let gr = slice_index / cols;
                    let gc = slice_index % cols;
                    let h_off = gr * llm_sh;
                    let w_off = gc * llm_sw;

                    if s_bs > 0 {
                        let slice_start_pos = s_bs - 1;
                        if slice_start_pos >= group_start && slice_start_pos < len {
                            positions[slice_start_pos][1] = base + h_off;
                            positions[slice_start_pos][2] = base + w_off;
                        }
                    }
                    let (end_h, end_w) = if sh > 0 && sw > 0 {
                        (h_off + sh - 1, w_off + sw - 1)
                    } else {
                        (h_off, w_off)
                    };
                    if s_be < group_end {
                        positions[s_be][1] = base + end_h;
                        positions[s_be][2] = base + end_w;
                    }

                    if sh > 0 && sw > 0 && sh * sw == n_s {
                        for ih in 0..sh {
                            for iw in 0..sw {
                                let index = s_bs + ih * sw + iw;
                                if index < s_be && index < len {
                                    positions[index] = [base, base + h_off + ih, base + w_off + iw];
                                }
                            }
                        }
                    } else {
                        for offset in 0..n_s {
                            let index = s_bs + offset;
                            if index < s_be && index < len {
                                let value = base + offset;
                                positions[index] = [value, value, value];
                            }
                        }
                    }
                }

                for (slice_index, pair) in image.slices.windows(2).enumerate() {
                    let gap_s = pair[0].1;
                    let gap_e = pair[1].0;
                    if gap_e <= gap_s + 2 {
                        continue;
                    }
                    let row_ended = slice_index / cols;
                    let boundary_h = ((row_ended + 1) * llm_sh).saturating_sub(1);
                    let right_edge_w = cols * llm_sw;
                    for (nl_pos, slot) in positions
                        .iter_mut()
                        .enumerate()
                        .take(gap_e.saturating_sub(1))
                        .skip(gap_s + 1)
                    {
                        if nl_pos < len {
                            slot[1] = base + boundary_h;
                            slot[2] = base + right_edge_w;
                        }
                    }
                }

                pos = base + canvas_h.max(canvas_w) + 1;
                cursor = group_end;
            }
            Group::Video(frames) => {
                let first = frames[0];
                let last = frames[frames.len() - 1];
                let group_start = first.source_start.saturating_sub(1);
                let mut group_end = visual_end(last);
                group_end = advance_past_structural(tokens, &structural_ids, group_end, len);

                if group_start > cursor {
                    let text_len = group_start - cursor;
                    assign_text(&mut positions, cursor, group_start, pos);
                    pos += text_len;
                }

                let mut frame_cursor = group_start;
                for image in frames {
                    let t_bs = image.source_start;
                    let t_be = image.source_end;
                    let im_start_pos = t_bs.saturating_sub(1);

                    if im_start_pos > frame_cursor {
                        let gap_len = im_start_pos - frame_cursor;
                        assign_text(&mut positions, frame_cursor, im_start_pos, pos);
                        pos += gap_len;
                        // Buffer so the next frame's halo does not collide with
                        // the last separator token.
                        pos += 1;
                    }

                    let base_f = pos;
                    let halo_lo_f = base_f.saturating_sub(1);
                    let n_thumb = t_be.saturating_sub(t_bs);
                    let (llm_th, llm_tw) =
                        compute_llm_grid(n_thumb, image.target.0, image.target.1);

                    let (llm_sh, llm_sw, f_cols, canvas_h, canvas_w) = if !image.slices.is_empty() {
                        let (f_cols, f_rows) = slice_grid_columns(&image.slices);
                        let (s0_start, s0_end, s0_target) = image.slices[0];
                        let (llm_sh, llm_sw) = compute_llm_grid(
                            s0_end.saturating_sub(s0_start),
                            s0_target.0,
                            s0_target.1,
                        );
                        (llm_sh, llm_sw, f_cols, f_rows * llm_sh, f_cols * llm_sw)
                    } else {
                        (0, 0, 0, llm_th.max(1), llm_tw.max(1))
                    };

                    let mut frame_end = visual_end(image);
                    frame_end =
                        advance_past_structural(tokens, &structural_ids, frame_end, group_end);
                    if frame_end > im_start_pos {
                        for value in &mut positions[im_start_pos..frame_end] {
                            *value = [base_f, base_f, base_f];
                        }
                    }
                    if im_start_pos < len {
                        positions[im_start_pos][1] = halo_lo_f;
                        positions[im_start_pos][2] = halo_lo_f;
                    }
                    if t_be < frame_end && t_be < len {
                        positions[t_be][1] = base_f + canvas_h;
                        positions[t_be][2] = base_f + canvas_w;
                    }

                    if llm_th > 0 && llm_tw > 0 && llm_th * llm_tw == n_thumb {
                        let (h_centres, w_centres): (Vec<usize>, Vec<usize>) =
                            if !image.slices.is_empty() && canvas_h > 0 && canvas_w > 0 {
                                (
                                    linspace_round(0, canvas_h - 1, llm_th),
                                    linspace_round(0, canvas_w - 1, llm_tw),
                                )
                            } else {
                                ((0..llm_th).collect(), (0..llm_tw).collect())
                            };
                        for (ih, &h_centre) in h_centres.iter().enumerate().take(llm_th) {
                            for (iw, &w_centre) in w_centres.iter().enumerate().take(llm_tw) {
                                let index = t_bs + ih * llm_tw + iw;
                                if index < t_be && index < len {
                                    positions[index] =
                                        [base_f, base_f + h_centre, base_f + w_centre];
                                }
                            }
                        }
                    } else {
                        for offset in 0..n_thumb {
                            let index = t_bs + offset;
                            if index < t_be && index < len {
                                let value = base_f + offset;
                                positions[index] = [value, value, value];
                            }
                        }
                    }

                    for (slice_index, &(s_bs, s_be, slice_target)) in
                        image.slices.iter().enumerate()
                    {
                        let n_s = s_be.saturating_sub(s_bs);
                        let (sh, sw) = compute_llm_grid(n_s, slice_target.0, slice_target.1);
                        let gr = slice_index / f_cols;
                        let gc = slice_index % f_cols;
                        let h_off = gr * llm_sh;
                        let w_off = gc * llm_sw;

                        if s_bs > 0 {
                            let slice_start_pos = s_bs - 1;
                            if slice_start_pos >= im_start_pos && slice_start_pos < len {
                                positions[slice_start_pos][1] = base_f + h_off;
                                positions[slice_start_pos][2] = base_f + w_off;
                            }
                        }
                        let (end_h, end_w) = if sh > 0 && sw > 0 {
                            (h_off + sh - 1, w_off + sw - 1)
                        } else {
                            (h_off, w_off)
                        };
                        if s_be < frame_end && s_be < len {
                            positions[s_be][1] = base_f + end_h;
                            positions[s_be][2] = base_f + end_w;
                        }

                        if sh > 0 && sw > 0 && sh * sw == n_s {
                            for ih in 0..sh {
                                for iw in 0..sw {
                                    let index = s_bs + ih * sw + iw;
                                    if index < s_be && index < len {
                                        positions[index] =
                                            [base_f, base_f + h_off + ih, base_f + w_off + iw];
                                    }
                                }
                            }
                        } else {
                            for offset in 0..n_s {
                                let index = s_bs + offset;
                                if index < s_be && index < len {
                                    let value = base_f + offset;
                                    positions[index] = [value, value, value];
                                }
                            }
                        }
                    }

                    for (slice_index, pair) in image.slices.windows(2).enumerate() {
                        let gap_s = pair[0].1;
                        let gap_e = pair[1].0;
                        if gap_e <= gap_s + 2 {
                            continue;
                        }
                        let row_ended = slice_index / f_cols;
                        let boundary_h = ((row_ended + 1) * llm_sh).saturating_sub(1);
                        let right_edge_w = f_cols * llm_sw;
                        for (nl_pos, slot) in positions
                            .iter_mut()
                            .enumerate()
                            .take(gap_e.saturating_sub(1))
                            .skip(gap_s + 1)
                        {
                            if nl_pos < len {
                                slot[1] = base_f + boundary_h;
                                slot[2] = base_f + right_edge_w;
                            }
                        }
                    }

                    pos = base_f + canvas_h.max(canvas_w) + 1;
                    frame_cursor = frame_end;
                }

                if frame_cursor < group_end {
                    let trail_len = group_end - frame_cursor;
                    assign_text(&mut positions, frame_cursor, group_end, pos);
                    pos += trail_len;
                }
                cursor = group_end;
            }
        }
    }

    if cursor < len {
        assign_text(&mut positions, cursor, len, pos);
    }

    let mut global_max = 0usize;
    for position in &positions {
        for &axis in position {
            global_max = global_max.max(axis);
        }
    }
    let len_isize = len as isize;
    let rope_delta = global_max as isize + 1 - len_isize;
    let last = positions[len - 1];
    let decode_axis_delta = Some([
        last[0] as isize + 1 - len_isize,
        last[1] as isize + 1 - len_isize,
        last[2] as isize + 1 - len_isize,
    ]);
    (positions, rope_delta, decode_axis_delta)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn syntax() -> MiniCpmoSyntax {
        MiniCpmoSyntax {
            image: 248078,
            image_end: 248079,
            slice: 248088,
            slice_end: 248089,
            image_id_start: 248090,
            image_id_end: 248091,
            audio_start: 248070,
            audio_end: 248071,
            unk: 248077,
            listen: Some(248102),
            newline: Some(198),
            use_image_id: true,
            slice_mode: true,
        }
    }

    #[test]
    fn compute_llm_grid_matches_reference_cases() {
        assert_eq!(compute_llm_grid(64, 32, 32), (8, 8));
        assert_eq!(compute_llm_grid(32, 32, 16), (8, 4));
        assert_eq!(compute_llm_grid(16, 8, 8), (4, 4));
        assert_eq!(compute_llm_grid(4, 8, 8), (2, 2));
        assert_eq!(compute_llm_grid(0, 8, 8), (0, 0));
        assert_eq!(compute_llm_grid(64, 4, 4), (0, 0));
        assert_eq!(compute_llm_grid(1, 8, 8), (1, 1));
    }

    #[test]
    fn text_only_prompt_is_plain_1d_with_no_axis_delta() {
        let tokens = vec![1, 2, 3, 4];
        let (positions, rope_delta, decode_axis_delta) =
            assign_canvas_positions(&tokens, &[], &syntax(), 0);
        assert_eq!(positions, vec![[0, 0, 0], [1, 1, 1], [2, 2, 2], [3, 3, 3]]);
        assert_eq!(rope_delta, 0);
        assert_eq!(decode_axis_delta, None);
    }

    #[test]
    fn unsliced_image_places_halo_corners_and_trailing_text() {
        let syntax = syntax();
        let mut tokens = vec![10, syntax.image];
        tokens.extend(std::iter::repeat_n(syntax.unk, 64));
        tokens.push(syntax.image_end);
        tokens.push(11);
        let image = CanvasImage {
            source_start: 2,
            source_end: 66,
            target: (8, 8),
            slices: Vec::new(),
            slice_grid: None,
        };
        let (positions, rope_delta, decode_axis_delta) =
            assign_canvas_positions(&tokens, &[image], &syntax, 0);
        assert_eq!(tokens.len(), 68);
        assert_eq!(positions[0], [0, 0, 0]);
        // `<image>` sits at the halo one step before the image base.
        assert_eq!(positions[1], [1, 0, 0]);
        assert_eq!(positions[2], [1, 1, 1]);
        assert_eq!(positions[3], [1, 1, 2]);
        assert_eq!(positions[9], [1, 1, 8]);
        assert_eq!(positions[10], [1, 2, 1]);
        assert_eq!(positions[65], [1, 8, 8]);
        // `</image>` is one past the last grid coordinate on H and W.
        assert_eq!(positions[66], [1, 9, 9]);
        assert_eq!(positions[67], [10, 10, 10]);
        assert_eq!(rope_delta, 11 - 68);
        assert_eq!(decode_axis_delta, Some([-57, -57, -57]));
    }

    #[test]
    fn sliced_grid_places_row_newline_and_slice_corners() {
        let syntax = syntax();
        let mut tokens = Vec::new();
        tokens.push(syntax.image);
        tokens.extend(std::iter::repeat_n(syntax.unk, 64));
        tokens.push(syntax.image_end);
        for index in 0..4 {
            if index == 2 {
                tokens.push(999);
            }
            tokens.push(syntax.slice);
            tokens.extend(std::iter::repeat_n(syntax.unk, 16));
            tokens.push(syntax.slice_end);
        }
        tokens.push(7);
        let image = CanvasImage {
            source_start: 1,
            source_end: 65,
            target: (8, 8),
            slices: vec![
                (67, 83, (4, 4)),
                (85, 101, (4, 4)),
                (104, 120, (4, 4)),
                (122, 138, (4, 4)),
            ],
            slice_grid: Some((2, 2)),
        };
        let (positions, rope_delta, decode_axis_delta) =
            assign_canvas_positions(&tokens, &[image], &syntax, 0);
        assert_eq!(tokens.len(), 140);
        assert_eq!(positions[0], [0, 0, 0]);
        assert_eq!(positions[1], [0, 0, 0]);
        assert_eq!(positions[64], [0, 7, 7]);
        assert_eq!(positions[65], [0, 8, 8]);
        assert_eq!(positions[66], [0, 0, 0]);
        assert_eq!(positions[67], [0, 0, 0]);
        assert_eq!(positions[82], [0, 3, 3]);
        assert_eq!(positions[83], [0, 3, 3]);
        // Second slice in the top row starts one block to the right.
        assert_eq!(positions[84], [0, 0, 4]);
        assert_eq!(positions[100], [0, 3, 7]);
        assert_eq!(positions[101], [0, 3, 7]);
        // Row separator sits at H = last row of the ended row, W = right edge.
        assert_eq!(positions[102], [0, 3, 8]);
        assert_eq!(positions[103], [0, 4, 0]);
        assert_eq!(positions[119], [0, 7, 3]);
        assert_eq!(positions[137], [0, 7, 7]);
        assert_eq!(positions[138], [0, 7, 7]);
        assert_eq!(positions[139], [9, 9, 9]);
        assert_eq!(rope_delta, 10 - 140);
        assert_eq!(decode_axis_delta, Some([-130, -130, -130]));
    }

    #[test]
    fn non_monotonic_axes_and_per_axis_decode_delta_follow_the_last_token() {
        let syntax = syntax();
        let mut tokens = Vec::new();
        tokens.push(syntax.image);
        tokens.extend(std::iter::repeat_n(syntax.unk, 32));
        tokens.push(syntax.image_end);
        let image = CanvasImage {
            source_start: 1,
            source_end: 33,
            target: (8, 4),
            slices: Vec::new(),
            slice_grid: None,
        };
        let (positions, rope_delta, decode_axis_delta) =
            assign_canvas_positions(&tokens, &[image], &syntax, 0);
        assert_eq!(tokens.len(), 34);
        assert_eq!(positions[1], [0, 0, 0]);
        assert_eq!(positions[33], [0, 8, 4]);
        assert_eq!(rope_delta, 8 + 1 - 34);
        assert_eq!(decode_axis_delta, Some([1 - 34, 8 + 1 - 34, 4 + 1 - 34]));
        // Stepping from the grid into `</image>` is not monotonic on H or W
        // alone, and the final axis delta differs from the scalar delta.
        assert!(positions[32][1] < positions[33][1]);
        assert!(positions[33][2] > positions[32][2]);
        assert_eq!(decode_axis_delta, Some([-33, -25, -29]));
    }
}
