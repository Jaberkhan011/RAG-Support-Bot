import { useEffect, useRef, useState, type FormEvent, type KeyboardEvent, type ReactNode } from "react";

const paths = {
  plus: "M12 5v14M5 12h14",
  search: "m21 21-4.4-4.4M19 11a8 8 0 1 1-16 0 8 8 0 0 1 16 0Z",
  chat: "M20 11.5a7.5 7.5 0 0 1-7.5 7.5H5l1.6-3.1A7.5 7.5 0 1 1 20 11.5Z",
  arrow: "M12 19V5m-6 6 6-6 6 6",
  out: "M13 5h6v6m0-6-9 9M19 13v5a1 1 0 0 1-1 1H6a1 1 0 0 1-1-1V6a1 1 0 0 1 1-1h5",
  book: "M4 5h6a2 2 0 0 1 2 2v13a3 3 0 0 0-3-2H4V5Zm16 0h-6a2 2 0 0 0-2 2v13a3 3 0 0 1 3-2h5V5Z",
  lock: "M7 11V8a5 5 0 0 1 10 0v3M6 11h12a1 1 0 0 1 1 1v7a1 1 0 0 1-1 1H6a1 1 0 0 1-1-1v-7a1 1 0 0 1 1-1Zm6 4v2",
  menu: "M4 6h16M4 12h16M4 18h16",
  close: "m6 6 12 12M6 18 18 6",
  shield: "M12 22s7-3.5 7-10V5l-7-3-7 3v7c0 6.5 7 10 7 10Zm-3-10 2 2 4-4",
  alert: "M12 9v4m0 4h.01M10.3 4.7 3 18a1.5 1.5 0 0 0 1.3 2h15.4a1.5 1.5 0 0 0 1.3-2L13.7 4.7a2 2 0 0 0-3.4 0Z",
} as const;

type IconName = keyof typeof paths;
type Source = { document_id?: string; document_name?: string; source?: string; page?: string | number; chunk_id?: string };
type ChatResult = { answer: string; sources?: Source[] };
type Message = { id: string; question: string; result?: ChatResult; error?: string };
type Thread = { id: string; title: string; updated: number; messages: Message[] };
type Theme = "light" | "dark";
type Settings = { theme: Theme; rewrite: boolean };
const HISTORY_STORAGE_KEY = "zx-supportbot-chat-history";
const SETTINGS_STORAGE_KEY = "zx-supportbot-settings";

const prompts = [
  { label: "Freeze a card", question: "How do I freeze my debit card?" },
  { label: "Track a transfer", question: "How do I check the status of a transfer?" },
  { label: "Reset my password", question: "How do I reset my password?" },
] as const;

function Icon({ name, size = 18 }: { name: IconName; size?: number }) {
  return <svg aria-hidden="true" width={size} height={size} viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.65" strokeLinecap="round" strokeLinejoin="round" className="shrink-0"><path d={paths[name]} /></svg>;
}

function dateLabel(time: number) {
  const now = new Date();
  const yesterday = new Date();
  yesterday.setDate(now.getDate() - 1);
  const date = new Date(time);
  return date.toDateString() === now.toDateString() ? "Today" : date.toDateString() === yesterday.toDateString() ? "Yesterday" : new Intl.DateTimeFormat(undefined, { month: "short", day: "numeric" }).format(date);
}

function restoreSettings(): Settings {
  try {
    const value = JSON.parse(sessionStorage.getItem(SETTINGS_STORAGE_KEY) ?? "{}");
    return {
      theme: value.theme === "dark" ? "dark" : "light",
      rewrite: typeof value.rewrite === "boolean" ? value.rewrite : true,
    };
  } catch (cause) {
    console.warn("Could not restore settings.", cause);
    return { theme: "light", rewrite: true };
  }
}

function restoreThreads(): Thread[] {
  try {
    const value = JSON.parse(sessionStorage.getItem(HISTORY_STORAGE_KEY) ?? "[]");
    if (!Array.isArray(value)) return [];
    return value.filter((thread): thread is Thread =>
      typeof thread === "object" &&
      thread !== null &&
      typeof thread.id === "string" &&
      typeof thread.title === "string" &&
      typeof thread.updated === "number" &&
      Array.isArray(thread.messages) &&
      thread.messages.every((message: unknown) =>
        typeof message === "object" &&
        message !== null &&
        typeof (message as Message).id === "string" &&
        typeof (message as Message).question === "string"
      )
    );
  } catch (cause) {
    console.warn("Could not restore chat history.", cause);
    return [];
  }
}

function sourceTitle(source: Source) {
  return source.document_name || source.source || "Source document";
}

function Modal({ title, children, onClose }: { title: string; children: ReactNode; onClose: () => void }) {
  const dialog = useRef<HTMLDialogElement>(null);
  useEffect(() => { dialog.current?.showModal(); }, []);
  return <dialog ref={dialog} onClose={onClose} onClick={(event) => { if (event.target === event.currentTarget) dialog.current?.close(); }} className="m-auto w-[calc(100%-2rem)] max-w-lg rounded-2xl border border-line bg-paper p-5 text-ink shadow-xl backdrop:bg-black/55 sm:p-6" aria-labelledby="dialog-title">
    <div className="mb-3 flex items-start justify-between gap-3"><h2 id="dialog-title" className="pt-2 text-xl font-bold">{title}</h2><button aria-label="Close citation" className="grid size-11 shrink-0 place-items-center rounded-xl bg-mint text-forest" onClick={() => dialog.current?.close()}><Icon name="close" /></button></div>
    {children}
  </dialog>;
}

function Citation({ number, source, onOpen }: { number: number; source: Source; onOpen: (source: Source) => void }) {
  return <button type="button" onClick={() => onOpen(source)} aria-label={`Open citation ${number}: ${sourceTitle(source)}`} className="inline-grid min-h-11 min-w-11 place-items-center align-middle text-forest"><span className="grid size-5 place-items-center rounded-md bg-mint text-xs font-bold">{number}</span></button>;
}

function SourceCard({ source, number, onOpen }: { source: Source; number: number; onOpen: (source: Source) => void }) {
  return <button onClick={() => onOpen(source)} className="group flex min-h-12 min-w-0 items-center gap-2.5 rounded-xl border border-line bg-paper px-3 py-2 text-left text-sm font-semibold text-forest hover:border-control-hover hover:bg-note">
    <span className="grid size-6 shrink-0 place-items-center rounded-md bg-mint text-xs font-bold">{number}</span><span className="flex-1">{sourceTitle(source)}</span><Icon name="out" size={15} />
  </button>;
}

function ReplyCard({ message, onOpen }: { message: Message; onOpen: (source: Source) => void }) {
  const sources = message.result?.sources ?? [];
  return <div className="min-w-0">
      <div className="mb-2 flex flex-wrap items-center gap-x-2.5 gap-y-1"><span className="text-sm font-bold text-ink">Support Assistant</span><span className="rounded-full bg-mint px-2 py-0.5 text-xs font-semibold text-forest">AI</span></div>
      <div className="rounded-2xl rounded-tl-md border border-line bg-paper px-4 py-3.5 text-sm leading-6 text-ink sm:px-5">
        {message.error ? <p role="alert" className="font-semibold text-alert">{message.error}</p> : message.result ? <>
          <p className="whitespace-pre-wrap">{message.result.answer}{sources[0] && <Citation number={1} source={sources[0]} onOpen={onOpen} />}</p>
          {sources.length > 0 && <div className="mt-3 border-t border-line pt-3">
            <div className="mb-2 flex items-center gap-2 text-sm font-semibold text-secondary"><Icon name="book" size={16} /> Citations</div>
            <div className="grid gap-2 sm:grid-cols-2">{sources.map((source, index) => <SourceCard key={`${source.chunk_id || source.document_id}-${index}`} source={source} number={index + 1} onOpen={onOpen} />)}</div>
          </div>}
        </> : <p className="flex items-center gap-2 text-secondary"><span className="inline-block size-2 animate-pulse rounded-full bg-forest" />Searching the knowledge base…</p>}
      </div>
  </div>;
}

async function chat(question: string, rewrite: boolean): Promise<ChatResult> {
  const response = await fetch("/api/chat", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ question, mode: "rag", provider: "local", retrieval: "hybrid", top_k: 10, rewrite, parent_context: true }),
  });
  const data = await response.json().catch(() => null);
  if (!response.ok) throw new Error(typeof data?.detail === "string" ? data.detail : `Request failed (${response.status})`);
  return data as ChatResult;
}

async function openPdf(documentId: string) {
  const tab = window.open("about:blank", "_blank");
  if (!tab) throw new Error("Allow pop-ups to open the cited PDF.");
  const response = await fetch(`/api/documents/${encodeURIComponent(documentId)}/file`);
  if (!response.ok) {
    tab.close();
    throw new Error(`Could not open cited PDF (${response.status}).`);
  }
  const objectUrl = URL.createObjectURL(await response.blob());
  tab.location.href = objectUrl;
  window.setTimeout(() => URL.revokeObjectURL(objectUrl), 60_000);
}

export default function App() {
  const [threads, setThreads] = useState<Thread[]>(restoreThreads);
  const [settings, setSettings] = useState<Settings>(restoreSettings);
  const [current, setCurrent] = useState<string | null>(null);
  const [draft, setDraft] = useState("");
  const [menu, setMenu] = useState(false);
  const [search, setSearch] = useState(false);
  const [filter, setFilter] = useState("");
  const [source, setSource] = useState<Source | null>(null);
  const [notice, setNotice] = useState("");
  const [busy, setBusy] = useState(false);
  const input = useRef<HTMLTextAreaElement>(null);
  const menuToggle = useRef<HTMLButtonElement>(null);
  const menuClose = useRef<HTMLButtonElement>(null);
  const viewport = useRef<HTMLDivElement>(null);
  const active = threads.find(thread => thread.id === current);
  const visible = [...threads].sort((a, b) => b.updated - a.updated).filter(thread => `${thread.title} ${thread.messages.map(item => item.question).join(" ")}`.toLowerCase().includes(filter.trim().toLowerCase()));

  useEffect(() => {
    if (viewport.current) viewport.current.scrollTop = viewport.current.scrollHeight;
  }, [active]);

  useEffect(() => { if (menu) menuClose.current?.focus(); }, [menu]);

  useEffect(() => {
    try {
      sessionStorage.setItem(HISTORY_STORAGE_KEY, JSON.stringify(threads));
    } catch (cause) {
      console.warn("Could not save chat history.", cause);
    }
  }, [threads]);

  useEffect(() => {
    try {
      sessionStorage.setItem(SETTINGS_STORAGE_KEY, JSON.stringify(settings));
    } catch (cause) {
      console.warn("Could not save settings.", cause);
    }
  }, [settings]);

  function closeMenu() {
    setMenu(false);
    menuToggle.current?.focus();
  }

  function start() {
    setCurrent(null);
    setDraft("");
    setNotice("");
    setMenu(false);
    input.current?.focus();
  }

  async function send(value: string) {
    const question = value.trim();
    if (!question || busy) return;
    const id = active?.id ?? crypto.randomUUID();
    const messageId = crypto.randomUUID();
    const updated = Date.now();
    const message: Message = { id: messageId, question };
    const thread: Thread = { id, updated, title: active?.title ?? (question.length > 42 ? `${question.slice(0, 41)}…` : question), messages: [...(active?.messages ?? []), message] };
    setThreads(list => [thread, ...list.filter(item => item.id !== id)]);
    setCurrent(id);
    setDraft("");
    setNotice("");
    setMenu(false);
    setBusy(true);
    try {
      const result = await chat(question, settings.rewrite);
      setThreads(list => list.map(item => item.id === id ? { ...item, messages: item.messages.map(entry => entry.id === messageId ? { ...entry, result } : entry) } : item));
    } catch (cause) {
      const error = cause instanceof Error ? cause.message : "Could not get an answer.";
      setThreads(list => list.map(item => item.id === id ? { ...item, messages: item.messages.map(entry => entry.id === messageId ? { ...entry, error } : entry) } : item));
    } finally {
      setBusy(false);
      input.current?.focus();
    }
  }

  function submit(event: FormEvent) { event.preventDefault(); void send(draft); }
  function composerKey(event: KeyboardEvent<HTMLTextAreaElement>) {
    if (event.key === "Enter" && !event.shiftKey && !event.nativeEvent.isComposing) { event.preventDefault(); void send(draft); }
  }

  async function openSource(sourceToOpen: Source) {
    setSource(sourceToOpen);
  }

  async function openCitationPdf() {
    if (!source?.document_id) return;
    try {
      await openPdf(source.document_id);
    } catch (cause) {
      setNotice(cause instanceof Error ? cause.message : "Could not open cited PDF.");
    }
  }

  return <div data-theme={settings.theme} className="flex h-dvh overflow-hidden bg-paper text-ink">
    {menu && <button aria-label="Close conversation menu" tabIndex={-1} className="fixed inset-0 z-20 bg-black/55 md:hidden" onClick={closeMenu} />}
    <aside onKeyDown={(event) => { if (menu && event.key === "Escape") closeMenu(); }} className={`${menu ? "flex" : "hidden"} fixed inset-y-0 left-0 z-30 w-[min(17rem,85vw)] flex-col bg-rail px-4 pb-4 text-rail-text md:static md:flex md:w-[255px] md:shrink-0 lg:w-[270px] lg:px-5`} aria-label="Conversation sidebar">
      <div className="flex h-[73px] shrink-0 items-center gap-3 border-b border-rail-line px-1">
        <div className="flex-1"><div className="text-lg leading-tight font-bold tracking-tight">ZX Bank</div><div className="text-sm text-rail-muted">Customer support</div></div>
        <button ref={menuClose} aria-label="Close menu" className="grid size-11 place-items-center rounded-lg hover:bg-rail-hover md:hidden" onClick={closeMenu}><Icon name="close" /></button>
      </div>
      <div className="mt-5 flex gap-2">
        <button onClick={start} className="flex min-h-11 flex-1 items-center gap-2 rounded-xl border border-rail-line bg-rail-accent px-3 text-sm font-bold text-rail-accent-ink outline-offset-[-4px] hover:bg-rail-accent-hover"><Icon name="plus" /> New chat</button>
        <button aria-label="Search conversations" aria-expanded={search} onClick={() => { setSearch(!search); setFilter(""); }} className="grid size-11 place-items-center rounded-xl border border-rail-line text-rail-text hover:bg-rail-hover"><Icon name="search" /></button>
      </div>
      {search && <input autoFocus aria-label="Search conversation history" value={filter} onChange={(event) => setFilter(event.target.value)} placeholder="Search chats…" className="mt-3 min-h-11 w-full rounded-lg border border-rail-line bg-rail-panel px-3 text-sm placeholder:text-rail-muted" />}
      <nav aria-label="Conversation history" className="mt-6 min-h-0 flex-1 overflow-y-auto">
        <h2 className="mb-3 px-2 text-sm font-semibold text-rail-muted">Conversation history</h2>
        {!visible.length && <p className="px-2 text-sm text-rail-muted">Your chats will appear here.</p>}
        {visible.map((thread, index) => {
          const group = dateLabel(thread.updated);
          return <div key={thread.id}>
            {(index === 0 || group !== dateLabel(visible[index - 1].updated)) && <div className="mt-2 mb-1 px-2 text-sm text-rail-muted">{group}</div>}
            <button title={thread.title} aria-current={thread.id === current ? "page" : undefined} onClick={() => { setCurrent(thread.id); setDraft(""); setNotice(""); if (menu) closeMenu(); }} className={`mb-1 flex min-h-11 w-full items-center gap-2.5 rounded-xl px-2.5 text-left text-sm ${thread.id === current ? "bg-rail-current font-semibold" : "hover:bg-rail-hover"}`}><Icon name="chat" size={17} /><span className="min-w-0 flex-1 truncate">{thread.title}</span>{thread.id === current && <span className="size-1.5 shrink-0 rounded-full bg-current" />}</button>
          </div>;
        })}
      </nav>
      <section aria-labelledby="settings-title" className="mt-3 border-t border-rail-line pt-4">
        <h2 id="settings-title" className="mb-3 px-1 text-sm font-semibold text-rail-muted">Settings</h2>
        <button type="button" role="switch" aria-checked={settings.theme === "dark"} aria-label="Use dark mode" onClick={() => setSettings(value => ({ ...value, theme: value.theme === "light" ? "dark" : "light" }))} className="mb-2 flex min-h-12 w-full items-center justify-between gap-3 rounded-xl px-2 text-left text-sm text-rail-text hover:bg-rail-hover">
          <span><span className="block font-semibold">Dark mode</span><span className="text-xs text-rail-muted">{settings.theme === "dark" ? "On" : "Off"}</span></span>
          <span aria-hidden="true" className={`relative h-6 w-11 rounded-full border border-rail-line ${settings.theme === "dark" ? "bg-rail-accent" : "bg-rail-panel"}`}><span className={`absolute top-1 size-4 rounded-full transition-transform ${settings.theme === "dark" ? "translate-x-6 bg-rail-accent-ink" : "translate-x-1 bg-rail-text"}`} /></span>
        </button>
        <button type="button" role="switch" aria-checked={settings.rewrite} aria-label="Use query rewriting" onClick={() => setSettings(value => ({ ...value, rewrite: !value.rewrite }))} className="mb-3 flex min-h-12 w-full items-center justify-between gap-3 rounded-xl px-2 text-left text-sm text-rail-text hover:bg-rail-hover">
          <span><span className="block font-semibold">Query rewriting</span><span className="text-xs text-rail-muted">Improve search queries</span></span>
          <span aria-hidden="true" className={`relative h-6 w-11 rounded-full border border-rail-line ${settings.rewrite ? "bg-rail-accent" : "bg-rail-panel"}`}><span className={`absolute top-1 size-4 rounded-full transition-transform ${settings.rewrite ? "translate-x-6 bg-rail-accent-ink" : "translate-x-1 bg-rail-text"}`} /></span>
        </button>
        <div className="flex items-center gap-2 px-2 text-xs text-rail-muted"><Icon name="lock" size={14} /> Session-only chat history</div>
      </section>
    </aside>

    <main className="flex min-w-0 flex-1 flex-col">
      <header className="flex h-[73px] shrink-0 items-center justify-between gap-3 border-b border-line bg-paper px-4 sm:px-7 lg:px-9">
        <div className="flex min-w-0 items-center gap-2 sm:gap-3">
          <button ref={menuToggle} aria-label="Open conversation history" aria-expanded={menu} onClick={() => setMenu(!menu)} className="grid size-11 shrink-0 place-items-center rounded-lg text-forest hover:bg-mint md:hidden"><Icon name="menu" /></button>
          <div className="min-w-0"><div className="text-base font-bold leading-tight">ZX Assistant</div><p className="text-sm leading-tight text-secondary">Digital banking support</p></div>
        </div>
      </header>

      <div ref={viewport} className="min-h-0 flex-1 overflow-y-auto overscroll-contain">
        <div className="mx-auto max-w-[870px] px-4 pt-5 pb-4 sm:px-8 sm:pt-7">
          <section className="rounded-2xl border border-hero-line bg-hero px-5 py-6 sm:px-7 sm:py-8">
            <div>
              <h1 className="text-[29px] leading-[1.07] font-bold tracking-[-.055em] text-hero-ink sm:text-[38px]">How can we help?</h1>
              <p className="mt-3 max-w-[460px] text-sm leading-6 text-secondary">Ask about cards, transfers, or your account. Answers are grounded in the provided documents.</p>
            </div>
          </section>
          {active ? <>
            <div className="my-4 flex items-center gap-3 text-sm font-medium text-secondary before:h-px before:flex-1 before:bg-line after:h-px after:flex-1 after:bg-line">{dateLabel(active.updated)}</div>
            <div role="log" aria-label="Chat messages" className="space-y-5">
              {active.messages.map(message => <div key={message.id} className="space-y-4">
                <div className="flex justify-end"><p className="max-w-[85%] rounded-2xl rounded-tr-md border border-line bg-primary px-4 py-2.5 text-sm leading-6 break-words text-primary-ink"><span className="sr-only">You: </span>{message.question}</p></div>
                <ReplyCard message={message} onOpen={openSource} />
              </div>)}
            </div>
          </> : <div className="mt-6 rounded-2xl border border-line bg-paper p-5"><p className="text-sm font-bold">Start a conversation</p><p className="mt-1 text-sm text-secondary">Type a banking question or choose a suggestion below.</p></div>}
        </div>
      </div>

      <footer className="shrink-0 border-t border-line bg-paper">
        <div className="mx-auto max-w-[870px] px-4 pt-2.5 pb-2.5 sm:px-8 sm:pt-3">
          <div aria-label="Suggested questions" className="mb-2 flex flex-wrap gap-1.5 sm:gap-2">
            {prompts.map(prompt => <button key={prompt.label} onClick={() => void send(prompt.question)} disabled={busy} className="inline-flex min-h-11 items-center gap-2 rounded-xl border border-line bg-paper px-2.5 text-sm font-semibold text-forest hover:border-control-hover hover:bg-mint disabled:opacity-50 sm:px-3"><Icon name="chat" size={16} /> {prompt.label}</button>)}
          </div>
          {notice && <p role="alert" className="mb-2 flex items-center gap-2 text-sm font-semibold text-alert"><Icon name="alert" />{notice}</p>}
          <form onSubmit={submit} className="flex items-end gap-2 rounded-2xl border border-control bg-paper p-1.5 pl-3 focus-within:border-forest sm:pl-4">
            <textarea ref={input} rows={1} maxLength={1500} value={draft} onChange={(event) => { setDraft(event.target.value); setNotice(""); }} onKeyDown={composerKey} aria-label="Your message" placeholder="Ask a banking question…" className="min-h-11 min-w-0 flex-1 resize-none rounded-md py-2.5 text-sm leading-6 placeholder:text-secondary" />
            <button type="submit" disabled={busy || !draft.trim()} aria-label="Send message" className="grid size-11 shrink-0 place-items-center rounded-xl border border-line bg-primary text-primary-ink outline-offset-[-4px] enabled:hover:bg-action-hover disabled:cursor-default disabled:bg-mint disabled:text-forest"><Icon name="arrow" size={20} /></button>
          </form>
          <p className="mt-2 flex items-center justify-center gap-1.5 text-center text-sm leading-5 text-secondary"><Icon name="lock" size={14} /> <span>Do not share passwords, PINs, or card numbers.</span></p>
        </div>
      </footer>
    </main>

    {source && <Modal title={sourceTitle(source)} onClose={() => setSource(null)}>
      <p className="mb-3 text-sm font-semibold text-forest">ZX Bank source · Page {source.page ?? "—"}</p>
      <p className="text-sm leading-6 text-secondary">This citation came from the document used to answer your question.</p>
      {source.document_id && <button type="button" onClick={() => void openCitationPdf()} className="mt-4 inline-flex min-h-11 items-center gap-2 rounded-xl border border-line bg-primary px-4 text-sm font-semibold text-primary-ink hover:bg-action-hover">Open cited PDF <Icon name="out" size={15} /></button>}
    </Modal>}
  </div>;
}
