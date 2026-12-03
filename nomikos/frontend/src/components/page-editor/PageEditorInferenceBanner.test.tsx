import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";

import { PageEditorInferenceBanner } from "./PageEditorInferenceBanner";

type BannerProps = {
  hasLocalCapacity: boolean;
  loading: boolean;
  settled: boolean;
  preferLocalInference: boolean;
  onRetry: () => void;
  onUseCloudInstead: () => void;
};

function renderBanner(overrides: Partial<BannerProps> = {}) {
  const props: BannerProps = {
    hasLocalCapacity: false,
    loading: false,
    settled: true,
    preferLocalInference: true,
    onRetry: vi.fn(),
    onUseCloudInstead: vi.fn(),
    ...overrides,
  };
  return { props, ...render(<PageEditorInferenceBanner {...props} />) };
}

function openInstructions() {
  fireEvent.click(screen.getByRole("button", { name: /how to run it here/i }));
}

describe("PageEditorInferenceBanner", () => {
  beforeEach(() => {
    window.localStorage.clear();
  });

  it("lets a reader dismiss the idle note and remembers it", async () => {
    const hint = /jobs run on this computer/i;
    const { unmount } = renderBanner({ preferLocalInference: false });

    expect(screen.getByText(hint)).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: /^dismiss$/i }));
    expect(screen.queryByText(hint)).toBeNull();

    // A note dismissed on one page that returns on the next has not been
    // dismissed in any sense the reader would recognise.
    unmount();
    renderBanner({ preferLocalInference: false });
    await waitFor(() => {
      expect(screen.queryByText(hint)).toBeNull();
    });
  });

  it("hands focus to the editor when the dismissed banner takes it away", () => {
    // The banner is a sibling of <main class="pe-main">, not a descendant, so
    // an upward lookup finds nothing and focus lands on <body>: the next Tab
    // restarts at the top of the editor with nothing announced.
    const shell = globalThis.document.createElement("div");
    globalThis.document.body.append(shell);
    const main = globalThis.document.createElement("main");
    main.className = "pe-main";
    main.tabIndex = -1;

    try {
      render(
        <PageEditorInferenceBanner
          hasLocalCapacity={false}
          loading={false}
          settled={true}
          preferLocalInference={false}
          onRetry={vi.fn()}
          onUseCloudInstead={vi.fn()}
        />,
        { container: shell },
      );
      shell.append(main);

      const dismiss = screen.getByRole("button", {
        name: /^dismiss$/i,
      });
      dismiss.focus();
      fireEvent.click(dismiss);

      expect(globalThis.document.activeElement).toBe(main);
    } finally {
      shell.remove();
    }
  });

  it("hides the running line until the agent stops", async () => {
    const running = /the agent is running on this computer/i;
    const { unmount } = renderBanner({ hasLocalCapacity: true });

    fireEvent.click(screen.getByRole("button", { name: /^dismiss$/i }));
    expect(screen.queryByText(running)).toBeNull();

    // A reload with the agent still up keeps the line hidden.
    unmount();
    const { rerender } = renderBanner({ hasLocalCapacity: true });
    await waitFor(() => {
      expect(screen.queryByText(running)).toBeNull();
    });

    // The agent stopping is news: jobs now go to the cloud, and that line
    // must show with its Retry even though the running line was dismissed.
    rerender(
      <PageEditorInferenceBanner
        hasLocalCapacity={false}
        loading={false}
        settled={true}
        preferLocalInference={true}
        onRetry={vi.fn()}
        onUseCloudInstead={vi.fn()}
      />,
    );
    expect(screen.getByText(/jobs go to the cloud/i)).toBeInTheDocument();
    expect(screen.getByRole("button", { name: /retry/i })).toBeInTheDocument();
    expect(window.localStorage.getItem("nomikos.agentStatusDismissed")).toBe(
      null,
    );
  });

  it("keeps a dismissed running line hidden when the preference read fails", async () => {
    window.localStorage.setItem("nomikos.agentStatusDismissed", "running");
    // A failed read leaves the hook's defaults: no preference, so "hint".
    renderBanner({ settled: false, preferLocalInference: false });

    await waitFor(() => {
      expect(
        screen.queryByRole("group", { name: /where inference runs/i }),
      ).toBeNull();
    });
    expect(window.localStorage.getItem("nomikos.agentStatusDismissed")).toBe(
      "running",
    );
  });

  it("keeps a dismissed running line hidden when the capacity read fails", async () => {
    window.localStorage.setItem("nomikos.agentStatusDismissed", "running");
    // The preference is known from an earlier read, but the refresh that
    // would report capacity failed, so "not running" is a default, not news.
    const { rerender } = renderBanner({ hasLocalCapacity: true });
    rerender(
      <PageEditorInferenceBanner
        hasLocalCapacity={false}
        loading={false}
        settled={false}
        preferLocalInference={true}
        onRetry={vi.fn()}
        onUseCloudInstead={vi.fn()}
      />,
    );

    await waitFor(() => {
      expect(screen.queryByText(/jobs go to the cloud/i)).toBeNull();
    });
    expect(
      screen.queryByText(/the agent is running on this computer/i),
    ).toBeNull();
    expect(window.localStorage.getItem("nomikos.agentStatusDismissed")).toBe(
      "running",
    );
  });

  it("offers no Retry while the agent is running", () => {
    renderBanner({ hasLocalCapacity: true });

    expect(
      screen.getByText(/the agent is running on this computer/i),
    ).toBeInTheDocument();
    expect(screen.queryByRole("button", { name: /retry/i })).toBeNull();
  });

  it("honours a hint dismissed under the old storage key", async () => {
    window.localStorage.setItem("nomikos.inferenceHintDismissed", "1");
    renderBanner({ preferLocalInference: false });

    await waitFor(() => {
      expect(screen.queryByText(/jobs run on this computer/i)).toBeNull();
    });
  });

  it("never remembers a dismissed check", async () => {
    const checking = /checking whether the nomikos agent is running/i;
    const { unmount } = renderBanner({ loading: true });

    fireEvent.click(screen.getByRole("button", { name: /^dismiss$/i }));
    expect(screen.queryByText(checking)).toBeNull();
    expect(window.localStorage.getItem("nomikos.agentStatusDismissed")).toBe(
      null,
    );

    unmount();
    renderBanner({ loading: true });
    await waitFor(() => {
      expect(screen.getByText(checking)).toBeInTheDocument();
    });
  });

  it("keeps showing the idle note when storage cannot be read", async () => {
    // Spied on the global itself, not on `Storage.prototype`: the suite stubs
    // `localStorage` with a plain object over a Map, so a prototype spy would
    // intercept nothing and this test would pass without proving anything.
    const getItem = vi
      .spyOn(window.localStorage, "getItem")
      .mockImplementation(() => {
        throw new Error("blocked");
      });
    try {
      renderBanner({ preferLocalInference: false });
      await waitFor(() => {
        expect(
          screen.getByText(/jobs run on this computer/i),
        ).toBeInTheDocument();
      });
    } finally {
      getItem.mockRestore();
    }
  });

  it("hides the agent controls once the account prefers the cloud", () => {
    renderBanner({ preferLocalInference: false });

    expect(screen.queryByRole("button", { name: /retry/i })).toBeNull();
    expect(
      screen.queryByRole("button", { name: /how to run it here/i }),
    ).toBeNull();
  });

  it("teaches the install as commands, never as a download link", () => {
    renderBanner();
    openInstructions();

    const dialog = screen.getByRole("dialog", {
      name: /run inference on this computer/i,
    });

    // The four per-OS installer URLs are gone with the workflow that built
    // them (#61). A link here would 404 at the next release cut; a command
    // cannot. Nothing in this panel may point at a release asset again.
    expect(screen.queryAllByRole("link")).toEqual([]);
    expect(dialog.innerHTML).not.toContain("releases/latest");
    expect(dialog.innerHTML).not.toContain("github.com");
  });

  it("does not nag while reading the account or when the agent is running", () => {
    const { rerender } = renderBanner({ loading: true });
    expect(
      screen.queryByRole("button", { name: /how to run it here/i }),
    ).toBeNull();

    rerender(
      <PageEditorInferenceBanner
        hasLocalCapacity={true}
        loading={false}
        settled={true}
        preferLocalInference={true}
        onRetry={vi.fn()}
        onUseCloudInstead={vi.fn()}
      />,
    );
    expect(
      screen.queryByRole("button", { name: /how to run it here/i }),
    ).toBeNull();
    expect(
      screen.getByText(/the agent is running on this computer/i),
    ).toBeTruthy();
  });
});
