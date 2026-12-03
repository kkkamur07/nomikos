import { act, renderHook } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";

import type { LineResponse } from "../../../api/client";
import type { TextSpan } from "../textSpans";
import { useStripTextTags } from "./useStripTextTags";

function segment(text: string, spans: TextSpan[]): LineResponse {
  return {
    id: "line-a",
    line_transcriptions: [
      {
        id: "gt-row",
        transcription_id: "gt",
        transcription_kind: "ground_truth",
        text,
        confidence: null,
        text_tags: spans,
      },
    ],
  } as unknown as LineResponse;
}

describe("useStripTextTags", () => {
  it("saves a tag on unchanged text at once, with the tag", async () => {
    const onSave = vi.fn(async () => true);
    const { result } = renderHook(() =>
      useStripTextTags({
        segment: segment("𝔄bc def", []),
        segmentId: "line-a",
        draft: "𝔄bc def",
        onSave,
      }),
    );
    act(() => result.current.setSelection({ start: 4, end: 7 }));
    await act(async () => result.current.apply("t-person"));
    expect(onSave).toHaveBeenCalledWith([
      { tag_id: "t-person", offset: 4, length: 3 },
    ]);
  });

  it("follows the typed draft and sends the shifted spans with the save", async () => {
    const onSave = vi.fn(async () => true);
    const stored = segment("abc def", [
      { tag_id: "t-person", offset: 4, length: 3 },
    ]);
    const { result, rerender } = renderHook(
      ({ draft }) =>
        useStripTextTags({
          segment: stored,
          segmentId: "line-a",
          draft,
          onSave,
        }),
      { initialProps: { draft: "abc def" } },
    );
    rerender({ draft: "XYabc def" });
    expect(result.current.spans).toEqual([
      { tag_id: "t-person", offset: 6, length: 3 },
    ]);
    expect(onSave).not.toHaveBeenCalled();
    await act(async () => {
      await result.current.save();
    });
    expect(onSave).toHaveBeenCalledWith([
      { tag_id: "t-person", offset: 6, length: 3 },
    ]);
    // Back to the stored text: the stored spans again.
    rerender({ draft: "abc def" });
    expect(result.current.spans).toEqual([
      { tag_id: "t-person", offset: 4, length: 3 },
    ]);
  });
});
