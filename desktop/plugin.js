/**
 * EPAC Live Monitor — Native Hermes Desktop Plugin
 *
 * Human-readable, zero-JSON live visibility into EPAC runs:
 * 1. Inline live chat card (`::epac{id="<run_id>"}`) right inside the Hermes session
 * 2. Dockable Right Pane ("EPAC") beside any chat
 * 3. Left Sidebar ("EPAC") -> full `/epac` Mission Control page
 * 4. Statusbar Chip (`statusBar.right`) + ⌘K Command Palette entry
 *
 * Plain ESM, loaded uncompiled by Hermes Desktop.
 * Only these imports resolve: @hermes/plugin-sdk, react, react/jsx-runtime.
 */

import {
  atom,
  Badge,
  Button,
  cn,
  EmptyState,
  GlyphSpinner,
  haptic,
  host,
  Input,
  PALETTE_AREA,
  ROUTES_AREA,
  SIDEBAR_NAV_AREA,
  StatusDot,
  Tip,
  TRANSCRIPT_DIRECTIVE_AREA,
  useQuery,
  useQueryClient,
  useValue
} from '@hermes/plugin-sdk'
import { useEffect, useState } from 'react'
import { jsx, jsxs } from 'react/jsx-runtime'

const ID = 'epac'
const RUNS_QUERY_KEY = ['plugin', 'epac', 'runs']
const $focusedRunId = atom('')
const $focusedTab = atom('live')

function openRunInMonitor(runId, tab = 'live') {
  if (runId) $focusedRunId.set(runId)
  if (tab) $focusedTab.set(tab)
  host.navigate('/epac')
}

function failedStageLabel(run) {
  const fp = (run?.failed_phase || '').toLowerCase()
  if (fp === 'planning') return 'Planner'
  if (fp === 'plan_critique' || fp === 'output_critique') return 'Critic'
  if (fp === 'acting') return 'Actor'
  if (fp.startsWith('expert')) return 'Expert'
  if (run?.error && /actor/i.test(run.error)) return 'Actor'
  if (run?.error && /critic/i.test(run.error)) return 'Critic'
  if (run?.error && /planner/i.test(run.error)) return 'Planner'
  return 'Stage'
}

function formatElapsed(startedAtMs, nowMs) {
  if (!startedAtMs) return ''
  const sec = Math.max(0, Math.floor((nowMs - startedAtMs) / 1000))
  if (sec < 60) return `${sec}s`
  const min = Math.floor(sec / 60)
  return `${min}m ${sec % 60}s`
}

function formatAgo(isoStr, nowMs) {
  if (!isoStr) return ''
  const ts = Date.parse(isoStr)
  if (!Number.isFinite(ts)) return ''
  const sec = Math.max(0, Math.floor((nowMs - ts) / 1000))
  if (sec < 60) return 'just now'
  const min = Math.floor(sec / 60)
  if (min < 60) return `${min}m ago`
  const hr = Math.floor(min / 60)
  if (hr < 24) return `${hr}h ago`
  return `${Math.floor(hr / 24)}d ago`
}

function shortModel(name) {
  if (!name) return '—'
  if (name === 'human') return 'You (Human)'
  const parts = String(name).split('/')
  return parts[parts.length - 1]
}

function statusTone(status) {
  if (status === 'running' || status === 'pending') return 'good'
  if (status === 'ready_for_expert' || status === 'awaiting_human') return 'warn'
  if (status === 'shipped') return 'good'
  if (status === 'failed') return 'bad'
  return 'muted'
}

function humanStatusLabel(status) {
  switch (status) {
    case 'running':
      return 'Running'
    case 'pending':
      return 'Starting'
    case 'ready_for_expert':
      return 'Ready for Sign-Off'
    case 'awaiting_human':
      return 'Needs Your Input'
    case 'shipped':
      return 'Shipped'
    case 'aborted':
      return 'Stopped'
    case 'failed':
      return 'Failed'
    default:
      return status || 'Unknown'
  }
}

function humanHeadline(run) {
  const stg = activeStageForPhase(run.phase)
  const model = shortModel(run.stages?.[stg])
  if (run.status === 'ready_for_expert') {
    const passes = run.actor_round || 1
    const files = run.files_changed || 0
    return {
      title: 'Ready for your sign-off',
      detail: `Critic approved after ${passes} pass${passes === 1 ? '' : 'es'}${files ? ` (${files} files changed)` : ''}. Review the summary or diff below, then click Ship & Merge or send follow-up guidance to refine further.`
    }
  }
  if (run.status === 'awaiting_human') {
    return {
      title: `Waiting on you (${run.human_wait?.stage || 'expert'} seat)`,
      detail: run.human_wait?.prompt || 'Provide your input below to continue the loop.'
    }
  }
  if (run.status === 'shipped') {
    return {
      title: 'Shipped and merged',
      detail: run.worktree_branch
        ? `Approved changes from ${run.worktree_branch} have been merged.`
        : 'Approved output has been finalized.'
    }
  }
  if (run.status === 'aborted') {
    return { title: 'Run stopped', detail: run.error || 'Stopped before shipping.' }
  }
  if (run.status === 'failed') {
    return { title: 'Stopped with an error', detail: run.error || 'A worker stage encountered an error.' }
  }
  switch (run.phase) {
    case 'planning':
      return {
        title: `Planner (${model}) is drafting a plan`,
        detail: 'Reading your workspace and turning your guidance into concrete tasks and a definition of done.'
      }
    case 'plan_critique':
      return {
        title: `Critic (${model}) is reviewing the plan`,
        detail: 'Checking for gaps, edge cases, and weak assumptions before any code is written.'
      }
    case 'acting':
      return {
        title: `Actor (${model}) is building in an isolated branch`,
        detail: 'Editing files and running real verification checks.'
      }
    case 'output_critique':
      return {
        title: `Critic (${model}) is verifying the output`,
        detail: 'Inspecting the real diff and tests against your original guidance with fresh eyes.'
      }
    default:
      return { title: 'EPAC loop active', detail: 'Working through refinement stages.' }
  }
}

function activeStageForPhase(phase) {
  switch (phase) {
    case 'planning':
      return 'planner'
    case 'plan_critique':
    case 'output_critique':
      return 'critic'
    case 'acting':
      return 'actor'
    case 'expert_review':
    case 'expert_question':
    case 'escalated':
      return 'expert'
    default:
      return ''
  }
}

function stageSubtext(run, key, activeStage, isRunning) {
  if (key === activeStage) {
    if (run.status === 'ready_for_expert') return 'Awaiting sign-off'
    if (run.status === 'awaiting_human') return 'Your turn'
    if (isRunning) return 'Working now…'
  }
  if (key === 'expert') {
    return run.status === 'shipped' ? 'Approved' : 'Guides & ships'
  }
  if (key === 'planner') {
    return run.plan_round > 0 ? `Plan pass ${run.plan_round}` : 'Pending'
  }
  if (key === 'actor') {
    if (run.actor_round > 0) {
      return run.files_changed ? `Pass ${run.actor_round} · ${run.files_changed} files` : `Pass ${run.actor_round}`
    }
    return 'Waiting on plan'
  }
  if (key === 'critic') {
    if (run.status === 'ready_for_expert' || run.status === 'shipped') return 'Satisfied'
    if (run.phase === 'plan_critique') return 'Checking plan'
    if (run.phase === 'output_critique') return 'Checking output'
    return 'Reviews every step'
  }
  return ''
}

function useNowTick(enabled) {
  const [now, setNow] = useState(() => Date.now())
  useEffect(() => {
    if (!enabled) return
    const t = setInterval(() => setNow(Date.now()), 1000)
    return () => clearInterval(t)
  }, [enabled])
  return now
}

function useEpacRuns() {
  const qc = useQueryClient()

  useEffect(() => {
    return host.onEvent('plugin.epac.updated', () => {
      void qc.invalidateQueries({ queryKey: RUNS_QUERY_KEY })
    })
  }, [qc])

  return useQuery({
    queryKey: RUNS_QUERY_KEY,
    queryFn: async () => {
      try {
        const res = await host.request('plugin.epac.runs', { limit: 50 })
        return Array.isArray(res?.runs) ? res.runs : []
      } catch {
        return []
      }
    },
    refetchInterval: query => {
      const list = Array.isArray(query.state.data) ? query.state.data : []
      const hasActive = list.some(r => r.status === 'running' || r.background_running)
      return hasActive ? 1500 : 6000
    }
  })
}

function StageStrip({ run, isRunning, compact = false }) {
  const activeStage = activeStageForPhase(run.phase)
  const stages = [
    ['1. Expert', 'expert'],
    ['2. Planner', 'planner'],
    ['3. Actor', 'actor'],
    ['4. Critic', 'critic']
  ]
  return jsx('div', {
    className: cn('grid gap-1.5', compact ? 'grid-cols-2 sm:grid-cols-4' : 'grid-cols-4'),
    children: stages.map(([label, key]) => {
      const isActive =
        key === activeStage &&
        (isRunning || run.status === 'ready_for_expert' || run.status === 'awaiting_human')
      return jsxs(
        'div',
        {
          key,
          className: cn(
            'rounded-md border px-2.5 py-2 transition-colors',
            isActive
              ? 'border-(--ui-accent) bg-(--chrome-action-hover)'
              : 'border-(--ui-stroke-tertiary)'
          ),
          children: [
            jsxs('div', {
              className: 'flex items-center justify-between text-[10px] font-semibold uppercase tracking-wider text-(--ui-text-tertiary)',
              children: [
                jsx('span', { children: label }),
                isActive && isRunning
                  ? jsx(GlyphSpinner, { className: 'text-(--ui-accent)', spinner: 'braille' })
                  : isActive
                  ? jsx(StatusDot, { tone: statusTone(run.status) })
                  : null
              ]
            }),
            jsx('div', {
              className: 'mt-0.5 truncate text-xs font-medium text-foreground',
              title: run.stages?.[key] || '',
              children: shortModel(run.stages?.[key])
            }),
            jsx('div', {
              className: 'mt-0.5 truncate text-[10px] text-(--ui-text-tertiary)',
              children: stageSubtext(run, key, activeStage, isRunning)
            })
          ]
        },
        key
      )
    })
  })
}

function PlanCards({ plan }) {
  if (!plan) {
    return jsx('div', {
      className: 'rounded-md border border-(--ui-stroke-tertiary) p-3 text-xs text-(--ui-text-tertiary)',
      children: 'Planner has not published a plan yet.'
    })
  }
  const tasks = Array.isArray(plan.tasks) ? plan.tasks : []
  const dod = Array.isArray(plan.definition_of_done) ? plan.definition_of_done : []
  const decisions = Array.isArray(plan.design_decisions) ? plan.design_decisions : []
  const risks = Array.isArray(plan.risks) ? plan.risks : []

  return jsxs('div', {
    className: 'flex flex-col gap-4 pb-2',
    children: [
      jsxs('div', {
        className: 'rounded-md border border-(--ui-stroke-tertiary) p-3',
        children: [
          jsxs('div', {
            className: 'flex items-center justify-between text-[10px] font-semibold uppercase tracking-wider text-(--ui-text-tertiary)',
            children: [
              jsx('span', { children: 'Approach Summary' }),
              jsx('span', { children: `Cycle ${plan.cycle || 1} · Plan pass ${plan.plan_round || 1}` })
            ]
          }),
          jsx('p', { className: 'mt-1.5 text-xs leading-relaxed text-foreground', children: plan.summary })
        ]
      }),

      dod.length
        ? jsxs('div', {
            className: 'flex flex-col gap-1.5',
            children: [
              jsx('div', { className: 'text-[10px] font-semibold uppercase tracking-wider text-(--ui-text-tertiary)', children: 'Definition of Done' }),
              ...dod.map((item, idx) =>
                jsxs(
                  'div',
                  {
                    key: idx,
                    className: 'flex items-start gap-2 rounded-md border border-(--ui-stroke-tertiary) px-2.5 py-1.5 text-xs text-(--ui-text-secondary)',
                    children: [
                      jsx(StatusDot, { className: 'mt-1.5 shrink-0', tone: 'good' }),
                      jsx('span', { children: item })
                    ]
                  },
                  idx
                )
              )
            ]
          })
        : null,

      tasks.length
        ? jsxs('div', {
            className: 'flex flex-col gap-2',
            children: [
              jsx('div', { className: 'text-[10px] font-semibold uppercase tracking-wider text-(--ui-text-tertiary)', children: `Tasks (${tasks.length})` }),
              ...tasks.map((task, idx) =>
                jsxs(
                  'div',
                  {
                    key: task.id || idx,
                    className: 'rounded-md border border-(--ui-stroke-tertiary) p-3',
                    children: [
                      jsx('div', { className: 'text-xs font-semibold text-foreground', children: `${idx + 1}. ${task.title}` }),
                      task.description
                        ? jsx('p', { className: 'mt-1 text-xs leading-relaxed text-(--ui-text-secondary)', children: task.description })
                        : null,
                      Array.isArray(task.files) && task.files.length
                        ? jsx('div', {
                            className: 'mt-2 flex flex-wrap gap-1',
                            children: task.files.map((f, i) =>
                              jsx(Badge, { key: i, variant: 'outline', children: f }, i)
                            )
                          })
                        : null,
                      task.verification
                        ? jsxs('div', {
                            className: 'mt-2 text-[11px] text-(--ui-text-tertiary)',
                            children: [jsx('strong', { children: 'Verify: ' }), task.verification]
                          })
                        : null
                    ]
                  },
                  task.id || idx
                )
              )
            ]
          })
        : null,

      decisions.length
        ? jsxs('div', {
            className: 'flex flex-col gap-1',
            children: [
              jsx('div', { className: 'text-[10px] font-semibold uppercase tracking-wider text-(--ui-text-tertiary)', children: 'Design Decisions' }),
              ...decisions.map((d, i) =>
                jsx('div', { key: i, className: 'text-xs text-(--ui-text-secondary)', children: `• ${d}` }, i)
              )
            ]
          })
        : null,

      risks.length
        ? jsxs('div', {
            className: 'flex flex-col gap-1',
            children: [
              jsx('div', { className: 'text-[10px] font-semibold uppercase tracking-wider text-(--ui-text-tertiary)', children: 'Risks & Edge Cases' }),
              ...risks.map((r, i) =>
                jsx('div', { key: i, className: 'text-xs text-(--ui-text-secondary)', children: `• ${r}` }, i)
              )
            ]
          })
        : null
    ]
  })
}

function ColorDiff({ diffText }) {
  if (!diffText) {
    return jsx('div', {
      className: 'rounded-md border border-(--ui-stroke-tertiary) p-3 text-xs text-(--ui-text-tertiary)',
      children: 'No code or document changes captured yet — waiting for Actor to finish a pass.'
    })
  }
  const lines = String(diffText).split('\n')
  return jsx('div', {
    className: 'rounded-md border border-(--ui-stroke-tertiary) p-2 font-mono text-[11px] leading-relaxed',
    children: lines.map((line, i) => {
      let cls = 'text-(--ui-text-secondary)'
      if (line.startsWith('+++') || line.startsWith('---') || line.startsWith('diff --git')) {
        cls = 'font-semibold text-foreground'
      } else if (line.startsWith('@@')) {
        cls = 'text-(--ui-accent)'
      } else if (line.startsWith('+')) {
        cls = 'bg-emerald-500/10 text-emerald-400'
      } else if (line.startsWith('-')) {
        cls = 'bg-destructive/10 text-destructive'
      }
      return jsx('div', { key: i, className: cn('whitespace-pre-wrap break-all px-1', cls), children: line || ' ' }, i)
    })
  })
}

function EpacChip() {
  const { data: runs = [] } = useEpacRuns()
  const active =
    runs.find(r => r.status === 'running' || r.background_running) ||
    runs.find(r => r.status === 'ready_for_expert' || r.status === 'awaiting_human') ||
    runs[0]

  const isRunning = Boolean(active && (active.status === 'running' || active.background_running))
  const now = useNowTick(isRunning)

  let label = 'EPAC'
  let tip = 'Open EPAC Live Monitor'
  let tone = 'muted'

  if (active) {
    tone = statusTone(active.status)
    const live = active.live || {}
    if (isRunning) {
      const stg = live.stage || activeStageForPhase(active.phase) || active.phase
      const perf = shortModel(live.performer || active.stages?.[stg] || '')
      const elapsed = formatElapsed(live.stage_started_at_ms, now)
      label = `EPAC · ${stg} (${perf})${elapsed ? ' ' + elapsed : ''}`
      tip = live.last_activity || active.title
    } else if (active.status === 'ready_for_expert') {
      label = `EPAC · Ready: ${active.title.slice(0, 26)}`
      tip = `Ready for sign-off — click to review & ship`
    } else if (active.status === 'awaiting_human') {
      label = `EPAC · Needs you`
      tip = active.human_wait?.prompt || active.title
    } else {
      label = `EPAC · ${humanStatusLabel(active.status)}`
      tip = active.title
    }
  }

  return jsx(Tip, {
    label: tip,
    children: jsx('button', {
      type: 'button',
      className: cn(
        'inline-flex h-full items-center gap-1.5 px-2 text-[0.6875rem] transition-colors',
        'text-(--ui-text-secondary) hover:bg-(--chrome-action-hover) hover:text-foreground'
      ),
      onClick: () => {
        haptic('tap')
        openRunInMonitor(active?.run_id || '')
      },
      children: jsxs('span', {
        className: 'inline-flex items-center gap-1.5',
        children: [
          isRunning
            ? jsx(GlyphSpinner, { className: 'text-(--ui-accent)', spinner: 'braille' })
            : jsx(StatusDot, { tone }),
          jsx('span', { className: 'max-w-[260px] truncate', children: label })
        ]
      })
    })
  })
}

/** Live auto-updating EPAC summary card embedded RIGHT INSIDE the chat session via `::epac{id="..."}`. */
function InlineEpacDirective({ attrs }) {
  const runId = (attrs?.id || attrs?.run || 'latest').trim()
  const qc = useQueryClient()
  const { data: runs = [] } = useEpacRuns()
  const [steerText, setSteerText] = useState('')
  const [showChecks, setShowChecks] = useState(false)
  const [showHistory, setShowHistory] = useState(false)
  const [busyAction, setBusyAction] = useState(false)

  const run = runId === 'latest' ? runs[0] : runs.find(r => r.run_id === runId) || runs[0]
  const isRunning = Boolean(run && (run.status === 'running' || run.background_running))
  const now = useNowTick(isRunning)

  if (!run) {
    return jsx('div', {
      className: 'my-2 rounded-lg border border-(--ui-stroke-tertiary) p-3 text-xs text-(--ui-text-tertiary)',
      children: 'Loading live EPAC run…'
    })
  }

  const live = run.live || {}
  const headline = humanHeadline(run)
  const elapsed = isRunning ? formatElapsed(live.stage_started_at_ms, now) : ''
  const activityTail = Array.isArray(live.activity_tail) ? live.activity_tail.slice(-4).reverse() : []
  const recentLog = Array.isArray(run.refinement_log) ? run.refinement_log : []
  const files = Array.isArray(run.files) ? run.files : []
  const previewFiles = Array.isArray(run.preview_files) ? run.preview_files : []
  const checks = Array.isArray(run.checks) ? run.checks : []
  const passedChecks = checks.filter(c => c.passed).length
  const guidanceChecks = Array.isArray(run.guidance_checks) ? run.guidance_checks : []
  const passedGuidance = guidanceChecks.filter(c => c.status === 'pass').length
  const suggestions = Array.isArray(run.suggestions) ? run.suggestions : []

  async function doAction(action, extra = {}) {
    if (busyAction) return
    setBusyAction(true)
    haptic('tap')
    try {
      await host.request('plugin.epac.action', { run_id: run.run_id, action, ...extra })
      if (action === 'steer') setSteerText('')
      if (action !== 'open') {
        await qc.invalidateQueries({ queryKey: RUNS_QUERY_KEY })
      }
    } catch (err) {
      host.notify({ kind: 'error', message: `EPAC ${action} failed: ${err?.message || err}` })
    } finally {
      setBusyAction(false)
    }
  }

  return jsxs('div', {
    className: 'my-2 flex flex-col gap-2.5 rounded-lg border border-(--ui-stroke-tertiary) p-3.5 text-xs text-foreground',
    children: [
      jsxs('div', {
        className: 'flex items-start justify-between gap-2',
        children: [
          jsxs('div', {
            className: 'min-w-0',
            children: [
              jsxs('div', {
                className: 'flex items-center gap-2',
                children: [
                  isRunning
                    ? jsx(GlyphSpinner, { className: 'text-(--ui-accent)', spinner: 'braille' })
                    : jsx(StatusDot, { tone: statusTone(run.status) }),
                  jsx('span', { className: 'truncate text-sm font-semibold', children: run.title })
                ]
              }),
              jsx('div', { className: 'mt-0.5 text-[11px] text-(--ui-text-secondary)', children: headline.title })
            ]
          }),
          jsxs('div', {
            className: 'flex shrink-0 items-center gap-1.5',
            children: [
              elapsed ? jsx('span', { className: 'text-[11px] text-(--ui-accent)', children: elapsed }) : null,
              jsx(Badge, { variant: 'outline', children: humanStatusLabel(run.status) })
            ]
          })
        ]
      }),

      jsx(StageStrip, { run, isRunning, compact: true }),

      run.status === 'failed'
        ? jsxs('div', {
            className: 'rounded-md border border-destructive/50 bg-destructive/10 p-2.5 text-xs',
            children: [
              jsx('div', {
                className: 'font-semibold text-destructive',
                children: `${failedStageLabel(run)} stopped with an error`
              }),
              jsx('div', {
                className: 'mt-1 whitespace-pre-wrap break-words text-[11px] text-foreground',
                children: run.error || 'Worker exited unexpectedly without returning its final summary.'
              }),
              jsx('div', {
                className: 'mt-1.5 text-[11px] text-(--ui-text-secondary)',
                children: `Your approved plan and any files already written are saved. Click Retry ${failedStageLabel(run)} below to resume right where it left off.`
              })
            ]
          })
        : null,

      isRunning && live.last_activity
        ? jsxs('div', {
            className: 'rounded-md border border-(--ui-stroke-tertiary) px-2.5 py-2 font-mono text-[11px]',
            children: [
              jsx('div', { className: 'text-foreground', children: live.last_activity }),
              ...activityTail.slice(1, 3).map((ev, i) =>
                jsx('div', { key: i, className: 'truncate text-[10px] text-(--ui-text-tertiary)', children: `${ev.stage}: ${ev.text}` }, i)
              )
            ]
          })
        : null,

      !isRunning && (run.output_summary || run.critic_rationale || files.length)
        ? jsxs('div', {
            className: 'flex flex-col gap-2 rounded-md border border-(--ui-stroke-tertiary) p-3',
            children: [
              // What Was Built
              run.output_summary
                ? jsxs('div', {
                    children: [
                      jsx('div', { className: 'text-[10px] font-semibold uppercase tracking-wider text-(--ui-text-tertiary)', children: 'What Was Built' }),
                      jsx('p', { className: 'mt-1 text-xs leading-relaxed text-foreground', children: run.output_summary })
                    ]
                  })
                : null,

              // Files changed + verification chips
              files.length || checks.length
                ? jsxs('div', {
                    className: 'flex flex-wrap items-center gap-1.5',
                    children: [
                      ...files.map((f, i) =>
                        jsx(
                          'button',
                          {
                            key: i,
                            type: 'button',
                            title: `Click to open ${f.path}`,
                            onClick: () => void doAction('open', { file: f.path }),
                            className: 'inline-flex items-center gap-1 rounded border border-(--ui-stroke-tertiary) px-2 py-0.5 font-mono text-[11px] text-foreground hover:border-(--ui-accent) hover:bg-(--chrome-action-hover)',
                            children: `${f.action === 'created' ? '+' : f.action === 'deleted' ? '-' : 'M'} ${f.path} (+${f.lines_added}${f.lines_removed ? `/-${f.lines_removed}` : ''})`
                          },
                          i
                        )
                      ),
                      checks.length
                        ? jsx(Badge, {
                            variant: 'outline',
                            children: `${passedChecks}/${checks.length} tests passed`
                          })
                        : null,
                      guidanceChecks.length
                        ? jsx(Badge, {
                            variant: 'outline',
                            children: `${passedGuidance}/${guidanceChecks.length} requirements verified`
                          })
                        : null
                    ]
                  })
                : null,

              // Critic verdict summary
              run.critic_rationale
                ? jsxs('div', {
                    className: 'border-t border-(--ui-stroke-tertiary) pt-2',
                    children: [
                      jsxs('div', {
                        className: 'flex items-center justify-between',
                        children: [
                          jsx('span', {
                            className: 'text-[10px] font-semibold uppercase tracking-wider text-(--ui-text-tertiary)',
                            children: `Critic Review (${shortModel(run.stages?.critic)})`
                          }),
                          guidanceChecks.length || suggestions.length
                            ? jsx('button', {
                                type: 'button',
                                onClick: () => setShowChecks(v => !v),
                                className: 'text-[11px] text-(--ui-accent) hover:underline',
                                children: showChecks
                                  ? 'Hide checklist'
                                  : `Show ${guidanceChecks.length} checks${suggestions.length ? ` & ${suggestions.length} notes` : ''}`
                              })
                            : null
                        ]
                      }),
                      jsx('p', { className: 'mt-1 text-[11px] leading-relaxed text-(--ui-text-secondary)', children: run.critic_rationale }),
                      showChecks
                        ? jsxs('div', {
                            className: 'mt-2 flex flex-col gap-1',
                            children: [
                              ...guidanceChecks.map((row, idx) =>
                                jsxs(
                                  'div',
                                  {
                                    key: idx,
                                    className: 'flex items-start gap-1.5 text-[11px]',
                                    children: [
                                      jsx(StatusDot, {
                                        className: 'mt-1.5 shrink-0',
                                        tone: row.status === 'pass' ? 'good' : row.status === 'fail' ? 'bad' : 'warn'
                                      }),
                                      jsx('span', { children: `${row.criterion}` })
                                    ]
                                  },
                                  idx
                                )
                              ),
                              suggestions.length
                                ? jsxs('div', {
                                    className: 'mt-1.5 border-t border-(--ui-stroke-tertiary) pt-1.5',
                                    children: [
                                      jsx('div', { className: 'text-[10px] font-semibold uppercase text-(--ui-text-tertiary)', children: 'Non-blocking Critic Notes' }),
                                      ...suggestions.map((s, idx) =>
                                        jsx('div', { key: idx, className: 'text-[11px] text-(--ui-text-tertiary)', children: `• ${s.message}` }, idx)
                                      )
                                    ]
                                  })
                                : null
                            ]
                          })
                        : null
                    ]
                  })
                : null,

              // Collapsible loop history (so process logs never crowd out the deliverable)
              recentLog.length
                ? jsxs('div', {
                    className: 'border-t border-(--ui-stroke-tertiary) pt-1.5',
                    children: [
                      jsx('button', {
                        type: 'button',
                        onClick: () => setShowHistory(v => !v),
                        className: 'text-[11px] text-(--ui-text-tertiary) hover:text-foreground',
                        children: showHistory ? 'Hide loop history' : `Loop history (${recentLog.length} steps)`
                      }),
                      showHistory
                        ? jsx('div', {
                            className: 'mt-1 flex flex-col gap-0.5',
                            children: recentLog.map((ev, i) =>
                              jsx('div', { key: i, className: 'text-[11px] text-(--ui-text-tertiary)', children: `• [${ev.stage}] ${ev.summary}` }, i)
                            )
                          })
                        : null
                    ]
                  })
                : null
            ]
          })
        : null,

      run.status === 'failed'
        ? jsxs('div', {
            className: 'flex flex-wrap items-center gap-1.5',
            children: [
              jsx(Button, {
                size: 'sm',
                disabled: busyAction,
                onClick: () => void doAction('retry'),
                children: `Retry ${failedStageLabel(run)}`
              }),
              jsx(Button, {
                size: 'sm',
                variant: 'outline',
                onClick: () => openRunInMonitor(run.run_id, 'live'),
                children: 'Inspect Details'
              })
            ]
          })
        : run.status === 'ready_for_expert'
        ? jsxs('div', {
            className: 'flex flex-col gap-2 rounded-md border border-(--ui-accent)/40 bg-(--chrome-action-hover)/50 p-2.5',
            children: [
              jsx('div', {
                className: 'text-[11px] text-foreground',
                children: previewFiles.length
                  ? `Step 1: Try ${previewFiles[0]} or inspect the diff. Step 2: Click Ship & Merge to merge into main, or type feedback below to refine.`
                  : 'Step 1: Review the summary and diff. Step 2: Click Ship & Merge to merge into main, or type feedback below to refine.'
              }),
              jsxs('div', {
                className: 'flex flex-wrap items-center gap-1.5',
                children: [
                  ...previewFiles.slice(0, 2).map((pf, idx) =>
                    jsx(
                      Button,
                      {
                        key: idx,
                        size: 'sm',
                        variant: 'secondary',
                        disabled: busyAction,
                        onClick: () => void doAction('open', { file: pf }),
                        children: pf.endsWith('.html') ? `Play / Open ${pf}` : `Open ${pf}`
                      },
                      idx
                    )
                  ),
                  jsx(Button, {
                    size: 'sm',
                    variant: 'outline',
                    onClick: () => openRunInMonitor(run.run_id, 'diff'),
                    children: 'View Diff'
                  }),
                  jsx(Button, {
                    size: 'sm',
                    variant: 'outline',
                    disabled: busyAction,
                    onClick: () => void doAction('open'),
                    children: 'Open Folder'
                  }),
                  jsx(Button, {
                    size: 'sm',
                    disabled: busyAction,
                    onClick: () => void doAction('ship'),
                    children: 'Ship & Merge'
                  })
                ]
              }),
              jsxs('div', {
                className: 'flex items-center gap-1.5',
                children: [
                  jsx(Input, {
                    value: steerText,
                    onChange: e => setSteerText(e.target.value),
                    placeholder: 'Want changes before shipping? Type guidance here…',
                    className: 'h-7 flex-1 text-xs',
                    onKeyDown: e => {
                      if (e.key === 'Enter' && steerText.trim()) {
                        void doAction('steer', { text: steerText.trim() })
                      }
                    }
                  }),
                  jsx(Button, {
                    size: 'sm',
                    variant: 'secondary',
                    disabled: busyAction || !steerText.trim(),
                    onClick: () => void doAction('steer', { text: steerText.trim() }),
                    children: 'Refine'
                  })
                ]
              })
            ]
          })
        : run.status !== 'shipped' && run.status !== 'aborted'
        ? jsxs('div', {
            className: 'flex flex-wrap items-center gap-1.5',
            children: [
              jsx(Input, {
                value: steerText,
                onChange: e => setSteerText(e.target.value),
                placeholder: 'Send mid-flight guidance…',
                className: 'h-7 min-w-[180px] flex-1 text-xs',
                onKeyDown: e => {
                  if (e.key === 'Enter' && steerText.trim()) {
                    void doAction('steer', { text: steerText.trim() })
                  }
                }
              }),
              jsx(Button, {
                size: 'sm',
                variant: 'secondary',
                disabled: busyAction || !steerText.trim(),
                onClick: () => void doAction('steer', { text: steerText.trim() }),
                children: 'Steer'
              }),
              jsx(Button, {
                size: 'sm',
                variant: 'outline',
                onClick: () => openRunInMonitor(run.run_id, 'live'),
                children: 'Open Monitor'
              }),
              isRunning
                ? jsx(Button, { size: 'sm', variant: 'outline', disabled: busyAction, onClick: () => void doAction('abort'), children: 'Stop' })
                : null
            ]
          })
        : jsxs('div', {
            className: 'flex flex-wrap items-center gap-1.5',
            children: [
              ...previewFiles.slice(0, 1).map((pf, idx) =>
                jsx(
                  Button,
                  {
                    key: idx,
                    size: 'sm',
                    variant: 'secondary',
                    disabled: busyAction,
                    onClick: () => void doAction('open', { file: pf }),
                    children: `Open ${pf}`
                  },
                  idx
                )
              ),
              jsx(Button, {
                size: 'sm',
                variant: 'outline',
                onClick: () => openRunInMonitor(run.run_id, 'diff'),
                children: 'View Full Run'
              })
            ]
          })
    ]
  })
}

function EpacMonitorView({ wide = false }) {
  const qc = useQueryClient()
  const { data: runs = [], isLoading } = useEpacRuns()
  const focusedId = useValue($focusedRunId)
  const tab = useValue($focusedTab)
  const setTab = next => $focusedTab.set(next)
  const [showFailed, setShowFailed] = useState(false)
  const [runFilter, setRunFilter] = useState('')
  const [steerText, setSteerText] = useState('')
  const [busyAction, setBusyAction] = useState(false)

  // Always keep the latest run AND the explicitly focused run visible even if failed!
  const latestId = runs[0]?.run_id || ''
  const olderFailedCount = runs.filter(
    r => (r.status === 'failed' || r.status === 'aborted') && r.run_id !== latestId && r.run_id !== focusedId
  ).length
  const statusFiltered = showFailed
    ? runs
    : runs.filter(
        r =>
          (r.status !== 'failed' && r.status !== 'aborted') ||
          r.run_id === latestId ||
          r.run_id === focusedId
      )
  const q = runFilter.trim().toLowerCase()
  const displayRuns = q
    ? statusFiltered.filter(
        r =>
          (r.title || '').toLowerCase().includes(q) ||
          (r.run_id || '').toLowerCase().includes(q) ||
          humanStatusLabel(r.status).toLowerCase().includes(q)
      )
    : statusFiltered.length
    ? statusFiltered
    : runs

  const selected =
    (focusedId ? runs.find(r => r.run_id === focusedId) : null) ||
    displayRuns[0] ||
    null
  const isRunning = Boolean(selected && (selected.status === 'running' || selected.background_running))
  const now = useNowTick(true)

  const { data: detailData } = useQuery({
    queryKey: ['plugin', 'epac', 'run', selected?.run_id || ''],
    enabled: Boolean(selected && (tab === 'diff' || tab === 'plan')),
    queryFn: async () => {
      if (!selected) return null
      const res = await host.request('plugin.epac.run', { run_id: selected.run_id })
      return res?.run || null
    },
    refetchInterval: isRunning ? 3000 : false
  })

  async function runAction(action, extra = {}) {
    if (!selected || busyAction) return
    setBusyAction(true)
    haptic('tap')
    try {
      await host.request('plugin.epac.action', {
        run_id: selected.run_id,
        action,
        ...extra
      })
      if (action === 'steer') setSteerText('')
      await qc.invalidateQueries({ queryKey: RUNS_QUERY_KEY })
      host.notify({ kind: 'info', message: `EPAC: ${action} applied to "${selected.title}"` })
    } catch (err) {
      host.notify({ kind: 'error', message: `EPAC action failed: ${err?.message || err}` })
    } finally {
      setBusyAction(false)
    }
  }

  if (isLoading) {
    return jsxs('div', {
      className: 'flex h-full items-center justify-center gap-2 p-4 text-xs text-(--ui-text-tertiary)',
      children: [jsx(GlyphSpinner, { spinner: 'braille' }), 'Loading EPAC runs…']
    })
  }

  if (!selected) {
    return jsx('div', {
      className: 'flex h-full items-center justify-center p-4',
      children: jsx(EmptyState, {
        title: 'No EPAC runs yet',
        description: 'Ask Hermes to run EPAC on a task in any chat to watch Planner, Actor, and Critic iterate live.'
      })
    })
  }

  const live = selected.live || {}
  const headline = humanHeadline(selected)
  const activityTail = Array.isArray(live.activity_tail) ? [...live.activity_tail].reverse() : []
  const refLog = Array.isArray(selected.refinement_log) ? [...selected.refinement_log].reverse() : []
  const elapsed = isRunning ? formatElapsed(live.stage_started_at_ms, now) : ''

  const runsPanel = jsxs('div', {
    className: cn(
      'flex flex-col gap-2 overflow-hidden',
      wide
        ? 'h-full w-[280px] shrink-0 border-r border-(--ui-stroke-tertiary) pr-3'
        : 'max-h-[168px] shrink-0 rounded-md border border-(--ui-stroke-tertiary) p-2'
    ),
    children: [
      jsxs('div', {
        className: 'flex items-center justify-between gap-2',
        children: [
          jsx('span', {
            className: 'text-[10px] font-semibold uppercase tracking-wider text-(--ui-text-tertiary)',
            children: `EPAC Runs (${displayRuns.length})`
          }),
          olderFailedCount > 0
            ? jsx('button', {
                type: 'button',
                onClick: () => setShowFailed(v => !v),
                className: 'text-[10px] text-(--ui-text-tertiary) hover:text-foreground',
                children: showFailed ? 'Hide failed' : `+${olderFailedCount} failed`
              })
            : null
        ]
      }),
      wide
        ? jsx(Input, {
            value: runFilter,
            onChange: e => setRunFilter(e.target.value),
            placeholder: 'Filter runs…',
            className: 'h-7 text-xs'
          })
        : null,
      jsx('div', {
        className: 'flex-1 overflow-y-auto',
        children: jsxs('table', {
          className: 'w-full border-collapse text-left',
          children: [
            jsx('thead', {
              className: 'sticky top-0 bg-background text-[10px] uppercase tracking-wider text-(--ui-text-tertiary)',
              children: jsxs('tr', {
                className: 'border-b border-(--ui-stroke-tertiary)',
                children: [
                  jsx('th', { className: 'py-1 pr-2 font-medium', children: 'Run' }),
                  !wide ? jsx('th', { className: 'py-1 pr-2 font-medium', children: 'Status' }) : null,
                  jsx('th', { className: 'py-1 text-right font-medium', children: 'When' })
                ]
              })
            }),
            jsx('tbody', {
              children: displayRuns.map(r => {
                const isSel = r.run_id === selected.run_id
                const isRunActive = r.status === 'running' || r.background_running
                return jsxs(
                  'tr',
                  {
                    key: r.run_id,
                    title: `${r.title} (#${r.run_id})`,
                    onClick: () => $focusedRunId.set(r.run_id),
                    className: cn(
                      'cursor-pointer border-b border-(--ui-stroke-tertiary)/50 transition-colors',
                      isSel ? 'bg-(--chrome-action-hover) text-foreground' : 'text-(--ui-text-secondary) hover:bg-(--chrome-action-hover)/50 hover:text-foreground'
                    ),
                    children: [
                      jsxs('td', {
                        className: 'max-w-0 py-1.5 pr-2',
                        children: [
                          jsxs('div', {
                            className: 'flex items-center gap-1.5',
                            children: [
                              isRunActive
                                ? jsx(GlyphSpinner, { className: 'shrink-0 text-(--ui-accent)', spinner: 'braille' })
                                : jsx(StatusDot, { className: 'shrink-0', tone: statusTone(r.status) }),
                              jsx('span', { className: cn('truncate text-[11px]', isSel && 'font-semibold'), children: r.title })
                            ]
                          }),
                          wide
                            ? jsx('div', {
                                className: 'mt-0.5 pl-3 text-[10px] text-(--ui-text-tertiary)',
                                children: `${humanStatusLabel(r.status)}${r.files_changed ? ` · ${r.files_changed} files` : ''}`
                              })
                            : null
                        ]
                      }),
                      !wide
                        ? jsx('td', {
                            className: 'whitespace-nowrap py-1.5 pr-2 text-[10px] text-(--ui-text-tertiary)',
                            children: humanStatusLabel(r.status)
                          })
                        : null,
                      jsx('td', {
                        className: 'whitespace-nowrap py-1.5 text-right text-[10px] text-(--ui-text-tertiary)',
                        children: formatAgo(r.updated_at, now)
                      })
                    ]
                  },
                  r.run_id
                )
              })
            })
          ]
        })
      })
    ]
  })

  const detailPanel = jsxs('div', {
    className: 'flex min-w-0 flex-1 flex-col gap-3 overflow-hidden',
    children: [
      // Plain-English Status Banner explaining what is happening and what to do next
      jsxs('div', {
        className: cn(
          'rounded-lg border p-3',
          selected.status === 'ready_for_expert' || selected.status === 'awaiting_human'
            ? 'border-(--ui-accent) bg-(--chrome-action-hover)'
            : 'border-(--ui-stroke-tertiary)'
        ),
        children: [
          jsxs('div', {
            className: 'flex items-center justify-between gap-2',
            children: [
              jsxs('div', {
                className: 'flex items-center gap-2 min-w-0',
                children: [
                  isRunning
                    ? jsx(GlyphSpinner, { className: 'text-(--ui-accent)', spinner: 'braille' })
                    : jsx(StatusDot, { tone: statusTone(selected.status) }),
                  jsx('div', { className: 'truncate text-sm font-semibold', children: headline.title })
                ]
              }),
              jsxs('div', {
                className: 'flex shrink-0 items-center gap-1.5',
                children: [
                  elapsed ? jsx('span', { className: 'text-[11px] font-medium text-(--ui-accent)', children: elapsed }) : null,
                  jsx(Badge, { variant: 'outline', children: `${humanStatusLabel(selected.status)} · Cycle ${selected.cycle}` })
                ]
              })
            ]
          }),
          jsx('p', { className: 'mt-1 text-xs text-(--ui-text-secondary)', children: headline.detail }),
          jsxs('div', {
            className: 'mt-2 flex flex-wrap items-center gap-3 text-[11px] text-(--ui-text-tertiary)',
            children: [
              selected.worktree_branch ? jsx('span', { children: `Branch: ${selected.worktree_branch}` }) : null,
              selected.files_changed ? jsx('span', { children: `Changes: ${selected.files_changed} files (+${selected.lines_added} / -${selected.lines_removed})` }) : null,
              selected.tokens?.total ? jsx('span', { children: `Tokens: ${selected.tokens.total.toLocaleString()}` }) : null,
              jsx('span', { children: `Run #${selected.run_id}` })
            ]
          })
        ]
      }),

      // 4-Stage Pipeline Strip
      jsx(StageStrip, { run: selected, isRunning, compact: !wide }),

      // Tabs
      jsxs('div', {
        className: 'flex items-center gap-1 border-b border-(--ui-stroke-tertiary) pb-1.5',
        children: [
          ['live', 'Summary & Live Feed'],
          ['plan', 'Plan'],
          ['diff', `Changes (${selected.files_changed || 0})`]
        ].map(([k, lbl]) =>
          jsx(
            'button',
            {
              key: k,
              type: 'button',
              onClick: () => setTab(k),
              className: cn(
                'rounded px-2.5 py-1 text-xs transition-colors',
                tab === k
                  ? 'bg-(--chrome-action-hover) font-medium text-foreground'
                  : 'text-(--ui-text-tertiary) hover:text-foreground'
              ),
              children: lbl
            },
            k
          )
        )
      }),

      // Main scrollable body (ZERO raw JSON!)
      jsx('div', {
        className: 'flex-1 overflow-y-auto pr-1',
        children:
          tab === 'diff'
            ? jsx(ColorDiff, { diffText: detailData?.diff })
            : tab === 'plan'
            ? jsx(PlanCards, { plan: detailData?.plan })
            : jsxs('div', {
                className: 'flex flex-col gap-3.5 pb-2',
                children: [
                  selected.output_summary || selected.preview_files?.length
                    ? jsxs('div', {
                        className: 'rounded-md border border-(--ui-stroke-tertiary) p-3',
                        children: [
                          jsx('div', { className: 'text-[10px] font-semibold uppercase tracking-wider text-(--ui-text-tertiary)', children: 'What Was Built' }),
                          selected.output_summary
                            ? jsx('p', { className: 'mt-1 text-xs leading-relaxed text-foreground', children: selected.output_summary })
                            : null,
                          jsxs('div', {
                            className: 'mt-2 flex flex-wrap items-center gap-1.5',
                            children: [
                              ...(selected.preview_files || []).map((pf, idx) =>
                                jsx(
                                  Button,
                                  {
                                    key: idx,
                                    size: 'sm',
                                    variant: 'secondary',
                                    disabled: busyAction,
                                    onClick: () => void runAction('open', { file: pf }),
                                    children: pf.endsWith('.html') ? `Play / Open ${pf}` : `Open ${pf}`
                                  },
                                  idx
                                )
                              ),
                              jsx(Button, {
                                size: 'sm',
                                variant: 'outline',
                                disabled: busyAction,
                                onClick: () => void runAction('open'),
                                children: 'Open Folder'
                              }),
                              ...(selected.files || []).map((f, idx) =>
                                jsx(
                                  Badge,
                                  {
                                    key: `f-${idx}`,
                                    variant: 'outline',
                                    children: `${f.action === 'created' ? '+' : 'M'} ${f.path} (+${f.lines_added})`
                                  },
                                  `f-${idx}`
                                )
                              )
                            ]
                          })
                        ]
                      })
                    : null,

                  selected.critic_rationale
                    ? jsxs('div', {
                        className: 'rounded-md border border-(--ui-stroke-tertiary) p-3',
                        children: [
                          jsx('div', {
                            className: 'text-[10px] font-semibold uppercase tracking-wider text-(--ui-text-tertiary)',
                            children: `Critic Review (${shortModel(selected.stages?.critic)})`
                          }),
                          jsx('p', { className: 'mt-1 text-xs leading-relaxed text-(--ui-text-secondary)', children: selected.critic_rationale })
                        ]
                      })
                    : null,

                  selected.guidance_checks?.length
                    ? jsxs('div', {
                        className: 'flex flex-col gap-1.5',
                        children: [
                          jsx('div', { className: 'text-[10px] font-semibold uppercase tracking-wider text-(--ui-text-tertiary)', children: 'Critic Guidance Scorecard' }),
                          ...selected.guidance_checks.map((row, idx) =>
                            jsxs(
                              'div',
                              {
                                key: idx,
                                className: 'flex items-start gap-2 rounded-md border border-(--ui-stroke-tertiary) px-2.5 py-1.5 text-xs',
                                children: [
                                  jsx(StatusDot, {
                                    className: 'mt-1.5 shrink-0',
                                    tone: row.status === 'pass' ? 'good' : row.status === 'fail' ? 'bad' : 'warn'
                                  }),
                                  jsxs('div', {
                                    children: [
                                      jsx('div', { className: 'font-medium text-foreground', children: row.criterion }),
                                      row.evidence
                                        ? jsx('div', { className: 'text-[11px] text-(--ui-text-tertiary)', children: row.evidence })
                                        : null
                                    ]
                                  })
                                ]
                              },
                              idx
                            )
                          )
                        ]
                      })
                    : null,

                  jsxs('div', {
                    className: 'flex flex-col gap-1.5',
                    children: [
                      jsx('div', { className: 'text-[10px] font-semibold uppercase tracking-wider text-(--ui-text-tertiary)', children: 'Refinement Timeline (What EPAC Did)' }),
                      ...refLog.slice(0, 15).map((ev, idx) =>
                        jsxs(
                          'div',
                          {
                            key: idx,
                            className: 'flex items-baseline gap-2 text-xs text-(--ui-text-secondary)',
                            children: [
                              jsx('span', { className: 'shrink-0 rounded border border-(--ui-stroke-tertiary) px-1.5 py-0.5 text-[10px] uppercase text-(--ui-text-tertiary)', children: ev.stage }),
                              jsx('span', { children: ev.summary })
                            ]
                          },
                          idx
                        )
                      )
                    ]
                  }),

                  activityTail.length
                    ? jsxs('div', {
                        className: 'flex flex-col gap-1',
                        children: [
                          jsx('div', { className: 'text-[10px] font-semibold uppercase tracking-wider text-(--ui-text-tertiary)', children: 'Live Worker Tool Activity' }),
                          jsx('div', {
                            className: 'rounded-md border border-(--ui-stroke-tertiary) p-2 font-mono text-[11px]',
                            children: activityTail.slice(0, 15).map((ev, idx) =>
                              jsxs(
                                'div',
                                {
                                  key: idx,
                                  className: 'flex items-baseline gap-1.5 py-0.5 text-(--ui-text-secondary)',
                                  children: [
                                    jsx('span', { className: 'shrink-0 text-[10px] text-(--ui-text-tertiary)', children: `[${ev.stage}]` }),
                                    jsx('span', { className: 'truncate', children: ev.text })
                                  ]
                                },
                                idx
                              )
                            )
                          })
                        ]
                      })
                    : null
                ]
              })
      }),

      // Footer controls
      jsxs('div', {
        className: 'flex flex-col gap-2 border-t border-(--ui-stroke-tertiary) pt-2.5',
        children: [
          jsxs('div', {
            className: 'flex gap-1.5',
            children: [
              jsx(Input, {
                value: steerText,
                onChange: e => setSteerText(e.target.value),
                placeholder: 'Give follow-up guidance (runs another refinement cycle)…',
                className: 'h-8 flex-1 text-xs',
                onKeyDown: e => {
                  if (e.key === 'Enter' && steerText.trim()) {
                    void runAction('steer', { text: steerText.trim() })
                  }
                }
              }),
              jsx(Button, {
                size: 'sm',
                variant: 'secondary',
                disabled: busyAction || !steerText.trim(),
                onClick: () => void runAction('steer', { text: steerText.trim() }),
                children: 'Send Guidance'
              })
            ]
          }),
          jsxs('div', {
            className: 'flex flex-wrap items-center gap-2',
            children: [
              selected.status === 'failed' || selected.status === 'aborted'
                ? jsx(Button, {
                    size: 'sm',
                    disabled: busyAction,
                    onClick: () => void runAction('retry'),
                    children: `Retry ${failedStageLabel(selected)}`
                  })
                : null,
              selected.status === 'ready_for_expert'
                ? jsx(Button, { size: 'sm', disabled: busyAction, onClick: () => void runAction('ship'), children: 'Ship & Merge' })
                : null,
              selected.status === 'awaiting_human' && selected.human_wait?.stage === 'actor'
                ? jsx(Button, { size: 'sm', disabled: busyAction, onClick: () => void runAction('done'), children: 'Ready for Critic' })
                : null,
              isRunning
                ? jsx(Button, { size: 'sm', variant: 'outline', disabled: busyAction, onClick: () => void runAction('abort'), children: 'Stop Run' })
                : null
            ]
          })
        ]
      })
    ]
  })

  return jsxs('div', {
    className: cn(
      'flex h-full overflow-hidden text-xs text-foreground',
      wide ? 'flex-row gap-4 p-4' : 'flex-col gap-2.5 p-3'
    ),
    children: [runsPanel, detailPanel]
  })
}

export default {
  id: ID,
  name: 'EPAC Live Monitor',
  register(ctx) {
    ctx.register({
      id: 'route',
      area: ROUTES_AREA,
      data: { path: '/epac' },
      render: () => jsx(EpacMonitorView, { wide: true })
    })

    ctx.register({
      id: 'sidebar-nav',
      area: SIDEBAR_NAV_AREA,
      order: 60,
      data: { path: '/epac', label: 'EPAC', codicon: 'sync' }
    })

    ctx.register({
      id: 'directive',
      area: TRANSCRIPT_DIRECTIVE_AREA,
      data: {
        name: 'epac',
        render: ({ attrs }) => jsx(InlineEpacDirective, { attrs })
      }
    })

    ctx.register({
      id: 'pane',
      area: 'panes',
      title: 'EPAC',
      data: { placement: 'right', width: '360px' },
      render: () => jsx(EpacMonitorView, { wide: false })
    })

    ctx.register({
      id: 'chip',
      area: 'statusBar.right',
      order: 120,
      render: () => jsx(EpacChip, {})
    })

    ctx.register({
      id: 'open-palette',
      area: PALETTE_AREA,
      data: {
        label: 'EPAC: Open Live Monitor',
        run: () => host.navigate('/epac')
      }
    })
  }
}
