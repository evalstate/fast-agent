import {
  AppBridge,
  PostMessageTransport,
  type McpUiSandboxProxyReadyNotification,
} from "@modelcontextprotocol/ext-apps/app-bridge";
import type { CallToolResult } from "@modelcontextprotocol/client";

interface BootstrapConfig {
  token: string;
  sandboxUrl: string;
  serverName: string;
  triggerTool: string;
  allowedCallbackTools: string[];
  toolInput: Record<string, unknown>;
  toolResult: CallToolResult;
  appHtml: string;
}

const metaEl = document.getElementById("host-meta")!;
const logEl = document.getElementById("host-log")!;
const iframe = document.getElementById("sandbox-frame") as HTMLIFrameElement;

function log(message: string): void {
  const ts = new Date().toISOString().slice(11, 19);
  logEl.textContent += `[${ts}] ${message}\n`;
}

function loadBootstrap(): BootstrapConfig {
  const el = document.getElementById("mcp-app-bootstrap");
  if (!el?.textContent) {
    throw new Error("Missing bootstrap payload");
  }
  return JSON.parse(el.textContent) as BootstrapConfig;
}

function waitForSandboxProxyReady(
  frame: HTMLIFrameElement,
  expectedOrigin: string,
): Promise<void> {
  const readyMethod: McpUiSandboxProxyReadyNotification["method"] =
    "ui/notifications/sandbox-proxy-ready";

  return new Promise((resolve) => {
    const listener = (event: MessageEvent) => {
      if (
        event.source === frame.contentWindow &&
        event.origin === expectedOrigin &&
        event.data?.method === readyMethod
      ) {
        window.removeEventListener("message", listener);
        resolve();
      }
    };
    window.addEventListener("message", listener);
  });
}

async function main(): Promise<void> {
  const config = loadBootstrap();
  const sandboxOrigin = new URL(config.sandboxUrl).origin;

  const rows: Array<[string, string]> = [
    ["Host origin: ", window.location.origin],
    ["Sandbox origin: ", sandboxOrigin],
    ["Server / trigger tool: ", `${config.serverName}.${config.triggerTool}`],
    ["Allowed app-only callback: ", config.allowedCallbackTools.join(", ")],
  ];
  metaEl.replaceChildren(
    ...rows.map(([label, value]) => {
      const row = document.createElement("div");
      row.append(document.createTextNode(label));
      const strong = document.createElement("strong");
      strong.textContent = value;
      row.append(strong);
      return row;
    }),
  );

  iframe.setAttribute("sandbox", "allow-scripts allow-same-origin");
  const proxyReady = waitForSandboxProxyReady(iframe, sandboxOrigin);
  iframe.src = config.sandboxUrl;
  log(`Loading sandbox proxy from ${config.sandboxUrl}`);
  await proxyReady;
  log("Sandbox proxy ready.");

  // Fixed narrow capabilities: only serverTools callback (no openLinks/resources/context).
  const bridge = new AppBridge(
    null,
    { name: "fast-agent-mcp-apps-demo", version: "0.1.0" },
    { serverTools: {} },
    {
      hostContext: {
        platform: "web",
        displayMode: "inline",
        availableDisplayModes: ["inline"],
      },
    },
  );

  bridge.oncalltool = async (params) => {
    log(`App requested tool callback: ${params.name}(${JSON.stringify(params.arguments ?? {})})`);
    if (!config.allowedCallbackTools.includes(params.name)) {
      throw new Error(`Tool '${params.name}' is not allowed for this app.`);
    }
    const response = await fetch("/api/tool-call", {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        "X-MCP-App-Token": config.token,
      },
      body: JSON.stringify({
        name: params.name,
        arguments: params.arguments ?? {},
      }),
    });
    if (!response.ok) {
      const detail = await response.text();
      throw new Error(`Host rejected callback (${response.status}): ${detail}`);
    }
    const result = (await response.json()) as CallToolResult;
    log(`Callback '${params.name}' succeeded on same fast-agent MCP connection.`);
    return result;
  };

  const initialized = new Promise<void>((resolve) => {
    bridge.oninitialized = () => resolve();
  });

  await bridge.connect(new PostMessageTransport(iframe.contentWindow!, iframe.contentWindow!));
  await bridge.sendSandboxResourceReady({ html: config.appHtml });
  log("Delivered app HTML into untrusted sandbox iframe; awaiting ui/initialize...");
  await initialized;
  log("App initialized. Sending preserved original tool input & result...");

  await bridge.sendToolInput({ arguments: config.toolInput });
  await bridge.sendToolResult(config.toolResult);
  log("Preserved original tool input & result delivered (trigger tool was NOT rerun).");
}

main().catch((err) => {
  log(`ERROR: ${err instanceof Error ? err.message : String(err)}`);
});
