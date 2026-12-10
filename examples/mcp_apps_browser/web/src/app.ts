import { App } from "@modelcontextprotocol/ext-apps";

interface CounterState {
  label: string;
  count: number;
  server_pid: number;
  session_id: string;
  trigger_calls: number;
  increment_calls: number;
}

const labelEl = document.getElementById("label")!;
const countEl = document.getElementById("count")!;
const triggerInputEl = document.getElementById("trigger-input")!;
const serverPidEl = document.getElementById("server-pid")!;
const sessionIdEl = document.getElementById("session-id")!;
const triggerCallsEl = document.getElementById("trigger-calls")!;
const incrementCallsEl = document.getElementById("increment-calls")!;
const statusEl = document.getElementById("status")!;
const incrementBtn = document.getElementById("increment-btn") as HTMLButtonElement;

function isCounterState(value: unknown): value is CounterState {
  if (!value || typeof value !== "object") {
    return false;
  }
  const obj = value as Record<string, unknown>;
  return (
    typeof obj.label === "string" &&
    typeof obj.count === "number" &&
    typeof obj.server_pid === "number" &&
    typeof obj.session_id === "string" &&
    typeof obj.trigger_calls === "number" &&
    typeof obj.increment_calls === "number"
  );
}

function parseState(result: {
  structuredContent?: unknown;
  content?: Array<{ type: string; text?: string }>;
}): CounterState | null {
  if (isCounterState(result.structuredContent)) {
    return result.structuredContent;
  }
  const textBlock = result.content?.find((item) => item.type === "text" && typeof item.text === "string");
  if (!textBlock?.text) {
    return null;
  }
  try {
    return JSON.parse(textBlock.text) as CounterState;
  } catch {
    return null;
  }
}

function renderState(state: CounterState, message: string): void {
  labelEl.textContent = state.label;
  countEl.textContent = String(state.count);
  serverPidEl.textContent = String(state.server_pid);
  sessionIdEl.textContent = state.session_id;
  triggerCallsEl.textContent = String(state.trigger_calls);
  incrementCallsEl.textContent = String(state.increment_calls);
  statusEl.textContent = message;
  statusEl.classList.remove("error");
  incrementBtn.disabled = false;
}

const app = new App({ name: "fast-agent-counter-app", version: "0.1.0" });

app.ontoolinput = (params) => {
  triggerInputEl.textContent = JSON.stringify(params.arguments ?? {});
};

app.ontoolresult = (result) => {
  const state = parseState(result);
  if (state) {
    renderState(state, "Loaded preserved initial tool result.");
  } else {
    statusEl.textContent = "Received tool result in unexpected format.";
    statusEl.classList.add("error");
  }
};

incrementBtn.addEventListener("click", async () => {
  incrementBtn.disabled = true;
  statusEl.textContent = "Calling app-only tool increment_counter on same MCP connection...";
  statusEl.classList.remove("error");
  try {
    const result = await app.callServerTool({
      name: "increment_counter",
      arguments: { step: 1 },
    });
    const state = parseState(result);
    if (state) {
      renderState(
        state,
        `Updated via app-only callback (PID ${state.server_pid}, trigger_calls=${state.trigger_calls}).`,
      );
    } else {
      throw new Error("Unexpected callback response format");
    }
  } catch (err) {
    statusEl.textContent = `Callback failed: ${err instanceof Error ? err.message : String(err)}`;
    statusEl.classList.add("error");
    incrementBtn.disabled = false;
  }
});

void app.connect();
