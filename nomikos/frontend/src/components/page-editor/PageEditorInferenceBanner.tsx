import { useEffect, useRef, useState } from "react";

import {
  AGENT_INSTALL_COMMAND,
  AGENT_INSTALL_COMMAND_PIP,
  AGENT_PAIR_COMMAND,
  AGENT_RUN_COMMAND,
} from "../../inference/constants";
import { HOST_PREFERENCE_HINT } from "../../inference/hostPreference";

/**
 * What this computer can currently take, and nothing about where a job went.
 *
 * Nothing here can fail a run: with `local_only` retired, no setting means an
 * absent agent implies "your work does not happen", so absence reads as an
 * ordinary announced state (ADR 0002).
 *
 * "Running" is the platform's answer, not this browser's: it is **capacity**
 * on the account (a device seen recently), the same fact submission uses to
 * fix an **execution target**. A loopback probe could disagree with it.
 */
function agentStatusText(state: AgentStatusState): string {
  switch (state) {
    case "hint":
      return HOST_PREFERENCE_HINT;
    case "checking":
      return "Checking whether the nomikos agent is running…";
    case "running":
      return "The agent is running on this computer.";
    case "not_running":
      return "The agent is not running on this computer, so jobs go to the cloud.";
  }
}

/** Which of the four lines the banner shows; also what a dismissal hides. */
type AgentStatusState = "hint" | "checking" | "running" | "not_running";

/** The states a dismissal is remembered for. "checking" is never one of them. */
type RememberedState = Exclude<AgentStatusState, "checking">;

function agentStatusState(
  preferLocalInference: boolean,
  loading: boolean,
  hasLocalCapacity: boolean,
): AgentStatusState {
  if (!preferLocalInference) return "hint";
  if (loading) return "checking";
  if (hasLocalCapacity) return "running";
  return "not_running";
}

type AgentStep = {
  id: string;
  lead: string;
  command: string;
  note?: string;
};

/**
 * Three commands, in the order they are run.
 *
 * Deliberately not four per-OS download buttons: there is one **published
 * package** and a hosted worker installs the same one, so a platform picker
 * here would be describing a distinction that does not exist.
 */
const AGENT_STEPS: AgentStep[] = [
  {
    id: "install",
    lead: "Install the agent",
    command: AGENT_INSTALL_COMMAND,
    note: `Needs uv 0.10 or newer. With pip instead: ${AGENT_INSTALL_COMMAND_PIP}`,
  },
  {
    id: "pair",
    lead: "Link this computer to your account",
    command: AGENT_PAIR_COMMAND,
    note: "It prints a code and a link. Approve it only if the code on the page matches the one in your terminal.",
  },
  {
    id: "run",
    lead: "Start taking work",
    command: AGENT_RUN_COMMAND,
    note: "Leave it running while you work. Closing it sends the next job to the cloud instead.",
  },
];

type PageEditorInferenceBannerProps = {
  /** **Capacity** for this account's own computer, as the platform reports it. */
  hasLocalCapacity: boolean;
  loading: boolean;
  /**
   * Whether `preferLocalInference` and `hasLocalCapacity` come from a
   * successful read of the account. While false (still reading, or the read
   * failed) they are defaults or a stale answer, so a saved dismissal is kept
   * and the line it hid stays hidden.
   */
  settled: boolean;
  /**
   * The account-level **host preference**, read only. The one control that
   * changes it lives in editor settings; a second copy here would read as a
   * per-run choice, which is exactly what ADR 0002 refuses to have.
   */
  preferLocalInference: boolean;
  onRetry: () => void;
  onUseCloudInstead: () => void;
};

/**
 * Where a viewer's dismissal of the status line is remembered, as the state it
 * hid ("hint", "running" or "not_running").
 *
 * Per browser rather than on the account: it carries no meaning for anyone
 * else, and a round trip to store "I have read one sentence" would be a
 * strange thing to spend a request on.
 */
const DISMISSED_KEY = "nomikos.agentStatusDismissed";

/** The key the idle hint used before every state could be dismissed. */
const LEGACY_HINT_DISMISSED_KEY = "nomikos.inferenceHintDismissed";

function readDismissed(): RememberedState | null {
  try {
    const value = window.localStorage.getItem(DISMISSED_KEY);
    if (value === "hint" || value === "running" || value === "not_running") {
      return value;
    }
    return window.localStorage.getItem(LEGACY_HINT_DISMISSED_KEY) === "1"
      ? "hint"
      : null;
  } catch {
    // A private window, or a browser set to block site data. Not knowing means
    // showing the line, which is the state a first-time reader gets anyway.
    return null;
  }
}

function writeDismissed(state: RememberedState | null) {
  try {
    window.localStorage.removeItem(LEGACY_HINT_DISMISSED_KEY);
    if (state === null) window.localStorage.removeItem(DISMISSED_KEY);
    else window.localStorage.setItem(DISMISSED_KEY, state);
  } catch {
    // Applies to this page either way; it just will not be remembered.
  }
}

export function PageEditorInferenceBanner({
  hasLocalCapacity,
  loading,
  settled,
  preferLocalInference,
  onRetry,
  onUseCloudInstead,
}: PageEditorInferenceBannerProps) {
  const bannerRef = useRef<HTMLDivElement | null>(null);
  const titleId = "pe-agent-install-title";
  const [modalOpen, setModalOpen] = useState(false);
  // Read on mount, not during the first render: the server has no
  // `localStorage`, and reading it inline would hydrate to different markup.
  // `undefined` means "not read yet" so the banner is withheld for that first
  // frame rather than shown and then yanked, which shifted the whole editor
  // column.
  const [dismissed, setDismissed] = useState<
    RememberedState | null | undefined
  >(undefined);
  const [checkingDismissed, setCheckingDismissed] = useState(false);

  useEffect(() => {
    setDismissed(readDismissed());
  }, []);

  const state = agentStatusState(
    preferLocalInference,
    loading,
    hasLocalCapacity,
  );
  const shouldPrompt = state === "not_running";

  /**
   * Every state can be dismissed, but a dismissal lasts only until the state
   * it hid changes: once the agent starts or stops, or the preference flips,
   * the line comes back. A researcher who hid "running" therefore still learns
   * that their jobs now go to the cloud. "Checking" is transient, so hiding it
   * lasts for this page view only and is never stored.
   */
  useEffect(() => {
    // Only a settled answer can contradict a dismissal: while the account is
    // being read, or after the read failed, the line says "hint" or "checking"
    // or "not running" by default, not by fact. A network blip must not bring
    // back a line the reader hid when nothing actually changed.
    if (!settled || loading || dismissed === undefined || dismissed === null) {
      return;
    }
    if (state !== dismissed) {
      setDismissed(null);
      writeDismissed(null);
    }
  }, [settled, loading, state, dismissed]);

  const hidden =
    dismissed === undefined ||
    // With a dismissal on record, wait for a settled answer rather than flash
    // a default line that the real state may hide again a moment later.
    ((loading || !settled) && dismissed !== null) ||
    (state === "checking" && checkingDismissed) ||
    state === dismissed;

  function handleDismiss() {
    // The button is about to unmount with the banner around it, so focus would
    // fall to <body> and the next Tab would restart from the top of the editor.
    // The banner is a *sibling* of the editor's main region, not a descendant,
    // so this looks across rather than up - `closest("main")` finds nothing.
    const shell = bannerRef.current?.parentElement;
    shell?.querySelector<HTMLElement>("main.pe-main")?.focus();
    if (state === "checking") {
      setCheckingDismissed(true);
      return;
    }
    setDismissed(state);
    writeDismissed(state);
  }

  useEffect(() => {
    if (!shouldPrompt) setModalOpen(false);
  }, [shouldPrompt]);

  useEffect(() => {
    if (!modalOpen) return;
    function onKeyDown(event: KeyboardEvent) {
      if (event.key === "Escape") setModalOpen(false);
    }
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [modalOpen]);

  function handleUseCloud() {
    setModalOpen(false);
    onUseCloudInstead();
  }

  function handleNotNow() {
    setModalOpen(false);
  }

  return (
    <>
      {modalOpen ? (
        <div
          className="modal-overlay pe-agent-install-overlay"
          role="presentation"
          onClick={(event) => {
            if (event.target === event.currentTarget) handleNotNow();
          }}
        >
          <div
            className="modal-panel pe-agent-install-modal"
            role="dialog"
            aria-modal="true"
            aria-labelledby={titleId}
            onClick={(event) => event.stopPropagation()}
          >
            <h2 id={titleId}>Run inference on this computer</h2>
            <p className="pe-agent-install-modal__lead">
              Run OCR and segmentation on your own computer&apos;s CPU instead
              of waiting for a hosted worker. Page images are stored in nomikos
              either way, and your browser downloads them from there.
            </p>
            <p className="pe-agent-install-modal__lead">
              It is three commands in a terminal. The same three on macOS,
              Windows and Linux.
            </p>
            <ol className="pe-agent-install-modal__steps">
              {AGENT_STEPS.map((step) => (
                <li key={step.id}>
                  <span className="pe-agent-install-modal__lead-in">
                    {step.lead}
                  </span>
                  <code className="pe-agent-install-modal__command">
                    {step.command}
                  </code>
                  {step.note ? (
                    <span className="pe-agent-install-modal__note">
                      {step.note}
                    </span>
                  ) : null}
                </li>
              ))}
            </ol>
            <p className="pe-agent-install-modal__note">
              This page notices on its own once the agent starts claiming - keep
              it open, or press Retry.
            </p>
            <div className="pe-agent-install-modal__actions">
              <button
                type="button"
                className="btn btn-ghost btn-block"
                onClick={handleUseCloud}
              >
                Use cloud inference instead
              </button>
              <button
                type="button"
                className="btn btn-ghost btn-block"
                onClick={handleNotNow}
              >
                Not now
              </button>
            </div>
          </div>
        </div>
      ) : null}
      {hidden ? null : (
        <div
          ref={bannerRef}
          className="pe-inference-banner"
          role="group"
          aria-label="Where inference runs"
        >
          <span className="pe-inference-banner__status" role="status">
            {agentStatusText(state)}{" "}
            {state === "checking" || state === "not_running" ? (
              <button
                type="button"
                className="pe-inference-banner__action"
                onClick={onRetry}
                disabled={loading}
              >
                {loading ? "Checking…" : "Retry"}
              </button>
            ) : null}{" "}
            {shouldPrompt ? (
              <button
                type="button"
                className="pe-inference-banner__action"
                onClick={() => setModalOpen(true)}
              >
                How to run it here
              </button>
            ) : null}
          </span>
          <button
            type="button"
            className="pe-inference-banner__dismiss"
            onClick={handleDismiss}
            aria-label="Dismiss"
            title="Dismiss"
          >
            ×
          </button>
        </div>
      )}
    </>
  );
}
