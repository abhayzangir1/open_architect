import React, { useState } from 'react';
import { Send, Sparkles, Lock, Square, CheckCircle2, X } from 'lucide-react';
import type { ChatMessage, RealizedBIM } from '../types';

interface Props {
  chat: ChatMessage[];
  bim?: RealizedBIM | null;
  isBusy: boolean;
  streamStatus?: string[];
  draftInput?: string;
  onDraftInputChange?: (val: string) => void;
  errorBanner?: { message: string; suggestions?: string[] } | null;
  onSendPrompt: (prompt: string) => Promise<void>;
  onCancelPrompt?: () => void;
  onClose?: () => void;
}

const QUICK_PROMPTS = [
  'Make kitchen bigger',
  'Add study room on first floor',
  'Switch to strict vastu',
  'Apply tropical courtyard theme',
];

export const ArchitectChat: React.FC<Props> = ({
  chat,
  bim,
  isBusy,
  streamStatus,
  draftInput,
  onDraftInputChange,
  errorBanner,
  onSendPrompt,
  onCancelPrompt,
  onClose,
}) => {
  const [localInput, setLocalInput] = useState(draftInput ?? '');
  const input = draftInput !== undefined ? draftInput : localInput;
  const setInput = (next: string) => {
    setLocalInput(next);
    onDraftInputChange?.(next);
  };

  const pinnedCount = bim
    ? Object.values(bim.spaces ?? {}).filter((r) => r.pinned_by_user).length
    : 0;

  const submit = async (text: string) => {
    const trimmed = text.trim();
    if (!trimmed || isBusy) return;
    setInput('');
    await onSendPrompt(trimmed);
  };

  return (
    <div className="h-full flex flex-col bg-slate-900 border-l border-slate-800">
      <div className="p-3 border-b border-slate-800 flex items-center justify-between">
        <div className="flex items-center gap-2">
          <Sparkles className="w-4 h-4 text-sky-400" />
          <span className="text-sm font-semibold text-white">StudioCrew AI Architect</span>
        </div>
        <div className="flex items-center gap-2">
          {pinnedCount > 0 && (
            <span className="text-[11px] text-amber-300 flex items-center gap-1 bg-amber-950/60 border border-amber-800 px-2 py-0.5 rounded-full">
              <Lock className="w-3 h-3" /> {pinnedCount} pinned
            </span>
          )}
          {onClose && (
            <button
              type="button"
              onClick={onClose}
              aria-label="Close AI chat drawer"
              className="p-1 rounded-lg bg-slate-800 hover:bg-slate-700 text-slate-300 hover:text-white cursor-pointer lg:hidden"
            >
              <X className="w-4 h-4" />
            </button>
          )}
        </div>
      </div>

      <div className="flex-1 overflow-y-auto p-3 space-y-2.5 text-xs">
        <div className="bg-slate-950 border border-slate-800 rounded-xl p-3 text-slate-300 space-y-2">
          <p>
            Request mid-task architectural edits, Vastu/code repairs, or Tier-2 physics decks. Pinned rooms stay locked while unpinned geometry adapts.
          </p>
          <div className="flex flex-wrap gap-1.5 pt-1">
            {QUICK_PROMPTS.map((qp) => (
              <button
                key={qp}
                type="button"
                disabled={isBusy}
                onClick={() => void submit(qp)}
                className="px-2 py-1 rounded-md bg-slate-800 hover:bg-slate-700 text-sky-300 text-[11px] cursor-pointer disabled:opacity-50"
              >
                + {qp}
              </button>
            ))}
          </div>
        </div>

        {chat.map((m, idx) => (
          <div
            key={idx}
            className={`rounded-xl p-2.5 leading-relaxed ${
              m.role === 'user'
                ? 'bg-sky-600/20 border border-sky-500/30 text-sky-100 ml-5'
                : 'bg-slate-950 border border-slate-800 text-slate-200 mr-3'
            }`}
          >
            <div className="text-[10px] uppercase tracking-wider text-slate-400 mb-0.5">
              {m.role === 'user' ? 'Client' : 'StudioCrew'}
            </div>
            <div>{m.content}</div>
            {m.steps && m.steps.length > 0 && (
              <div className="mt-1.5 pt-1.5 border-t border-slate-800/80 space-y-0.5 text-[10px] text-slate-400">
                {m.steps.slice(-4).map((st, si) => (
                  <div key={si} className="truncate">
                    • <span className="text-sky-300">{st.role}</span>: {st.message}
                  </div>
                ))}
              </div>
            )}
          </div>
        ))}

        {isBusy && streamStatus && streamStatus.length > 0 && (
          <div className="bg-slate-950 border border-sky-900/60 rounded-xl p-2.5 space-y-1 text-[11px] text-slate-300">
            <div className="text-[10px] font-semibold uppercase tracking-wider text-sky-400">
              Live StudioCrew SSE Progress
            </div>
            {streamStatus.map((line, i) => (
              <div key={i} className="flex items-center gap-1.5">
                <CheckCircle2 className="w-3 h-3 text-emerald-400 shrink-0" />
                <span>{line}</span>
              </div>
            ))}
          </div>
        )}

        {errorBanner && (
          <div className="bg-rose-950/50 border border-rose-800 rounded-xl p-2.5 text-rose-200 space-y-1.5">
            <div className="font-semibold">Constraint / Revision Notice</div>
            <div>{errorBanner.message}</div>
            {errorBanner.suggestions && errorBanner.suggestions.length > 0 && (
              <ul className="list-disc list-inside text-[11px] text-rose-200/90">
                {errorBanner.suggestions.map((s, i) => (
                  <li key={i}>{s}</li>
                ))}
              </ul>
            )}
          </div>
        )}
      </div>

      <form
        onSubmit={(e) => {
          e.preventDefault();
          void submit(input);
        }}
        className="p-3 border-t border-slate-800 flex gap-2"
      >
        <input
          value={input}
          onChange={(e) => setInput(e.target.value)}
          placeholder="e.g. Add home study & run code repair..."
          className="flex-1 bg-slate-950 border border-slate-700 rounded-lg px-2.5 py-2 text-xs text-white placeholder-slate-500 focus:outline-none focus:border-sky-400"
        />
        {isBusy && onCancelPrompt && (
          <button
            type="button"
            onClick={onCancelPrompt}
            title="Cancel SSE Agent Stream"
            className="px-2.5 py-2 rounded-lg bg-rose-600 hover:bg-rose-500 text-white cursor-pointer"
          >
            <Square className="w-3.5 h-3.5 fill-current" />
          </button>
        )}
        <button
          type="submit"
          disabled={isBusy || !input.trim()}
          className="px-3 py-2 rounded-lg bg-sky-500 hover:bg-sky-400 disabled:opacity-50 text-white cursor-pointer"
        >
          <Send className="w-3.5 h-3.5" />
        </button>
      </form>
    </div>
  );
};
