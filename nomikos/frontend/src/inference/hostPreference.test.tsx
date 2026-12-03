import { act, renderHook, waitFor } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";

vi.mock("../api/client", () => ({
  api: {
    getExecutionPreference: vi.fn(),
    setExecutionPreference: vi.fn(),
  },
}));

import { api, type ExecutionPreferenceResponse } from "../api/client";
import { useHostPreference } from "./hostPreference";

const getExecutionPreference = vi.mocked(api.getExecutionPreference);

const running: ExecutionPreferenceResponse = {
  prefer_local_inference: true,
  preferred_execution_target: "local",
  available_targets: ["cloud", "local"],
};

describe("useHostPreference settled", () => {
  beforeEach(() => {
    getExecutionPreference.mockReset();
  });

  it("is settled after a successful read", async () => {
    getExecutionPreference.mockResolvedValue(running);
    const { result } = renderHook(() => useHostPreference());

    expect(result.current.settled).toBe(false);
    await waitFor(() => expect(result.current.settled).toBe(true));
    expect(result.current.hasLocalCapacity).toBe(true);
  });

  it("is not settled when the first read fails", async () => {
    getExecutionPreference.mockRejectedValue(new Error("offline"));
    const { result } = renderHook(() => useHostPreference());

    await waitFor(() => expect(result.current.loading).toBe(false));
    expect(result.current.settled).toBe(false);
    expect(result.current.error).not.toBeNull();
  });

  it("stops being settled when a later read fails", async () => {
    getExecutionPreference.mockResolvedValueOnce(running);
    const { result } = renderHook(() => useHostPreference());
    await waitFor(() => expect(result.current.settled).toBe(true));

    getExecutionPreference.mockRejectedValueOnce(new Error("offline"));
    await act(async () => {
      await result.current.refresh();
    });

    expect(result.current.loading).toBe(false);
    expect(result.current.settled).toBe(false);
  });
});
