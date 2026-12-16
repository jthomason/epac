/**
 * EPAC Live Monitor — Native Hermes Desktop Plugin
 *
 * Surfaces:
 * 1. Left Sidebar Nav item ("EPAC") -> full `/epac` Mission Control page
 * 2. Inline live chat directive `::epac{id="<run_id>"}` -> auto-updating card inside chat
 * 3. Dockable Right Pane ("EPAC") -> watch live beside any conversation
 * 4. Statusbar Chip (`statusBar.right`) + ⌘K Command Palette entry
 *
 * Plain ESM, loaded uncompiled by Hermes Desktop.
 * Only these imports resolve: @hermes/plugin-sdk, react, react/jsx-runtime.
 */

import {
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
  useQueryClient
} from '@hermes/plugin-sdk'
import { useEffect, useState } from 'react'
import { jsx, jsxs } from 'react/jsx-runtime'

const ID = 'epac'
const RUNS_QUERY_KEY = ['plugin', 'epac', 'runs']

function formatElapsed(startedAtMs, nowMs) {
  if (!startedAtMs) return ''
  const sec = Math.max(0, Math.floor((nowMs - startedAtMs) / 1000))
  if (sec < 60) return `${sec}s`
  const min = Math.floor(sec / 60)
  return `${min}m ${sec % 60}s`
}

function shortModel(name) {
  if (!name) return '—'
  const parts = String(name).split('/')
  return parts[parts.length - 1]
}

function statusTone(status) {
  if (status === 'running' || status === 'pending') return 'good'
  if (status === 'ready_for_expert' || status === 'awaiting_human') return 'warn'
  if (status === 'failed') return 'bad'
  return 'muted'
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
        const res = await host.request('plugin.epac.runs', { limit: 15 })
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

function EpacChip() {
  const { data: runs = [] } = useEpacRuns()
  const active =
    runs.find(r => r.status === 'running' || r.background_running) ||
    runs.find(r => r.status === 'ready_for_expert' || r.status === 'awaiting_human') ||
    runs[0]

  const isRunning = Boolean(active && (active.status === 'running' || active.background_running))
  const now = useNowTick(isRunning)

  let label = 'EPAC'
  let tip = 'EPAC Live Monitor — click to open'
  let tone = 'muted'

  if (active) {
    tone = statusTone(active.status)
    const live = active.live || {}
    if (isRunning) {
      const stg = live.stage || activeStageForPhase(active.phase) || active.phase
      const perf = shortModel(live.performer || active.stages?.[stg] || '')
      const elapsed = formatElapsed(live.stage_started_at_ms, now)
      label = `EPAC · ${stg} (${perf})${elapsed ? ' ' + elapsed : ''}`
      tip = live.last_activity || `Running ${active.run_id}`
    } else if (active.status === 'ready_for_expert') {
      label = `EPAC · Ready (${active.run_id})`
      tip = `Ready for Expert review: ${active.title}`
    } else if (active.status === 'awaiting_human') {
      label = `EPAC · Needs You (${active.run_id})`
      tip = active.human_wait?.prompt || 'Waiting for human seat'
    } else {
      label = `EPAC · ${active.status}`
      tip = `${active.run_id}: ${active.title}`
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
        host.navigate('/epac')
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

function InlineEpacDirective({ attrs }) {
  const runId = (attrs?.id || attrs?.run || 'latest').trim()
  const qc = useQueryClient()
  const { data: runs = [] } = useEpacRuns()
  const [busyAction, setBusyAction] = useState(false)

  const run = runId === 'latest' ? runs[0] : runs.find(r => r.run_id === runId) || runs[0]
  const isRunning = Boolean(run && (run.status === 'running' || run.background_running))
  const now = useNowTick(isRunning)

  if (!run) {
    return jsx('div', {
      className: 'my-2 rounded-lg border border-(--ui-stroke-tertiary) p-3 text-xs text-(--ui-text-tertiary)',
      children: `EPAC run ${runId} loading…`
    })
  }

  const live = run.live || {}
  const activeStage = activeStageForPhase(run.phase)
  const elapsed = isRunning ? formatElapsed(live.stage_started_at_ms, now) : ''
  const activityTail = Array.isArray(live.activity_tail) ? live.activity_tail.slice(-5).reverse() : []

  async function doAction(action) {
    if (busyAction) return
    setBusyAction(true)
    haptic('tap')
    try {
      await host.request('plugin.epac.action', { run_id: run.run_id, action })
      await qc.invalidateQueries({ queryKey: RUNS_QUERY_KEY })
    } catch (err) {
      host.notify({ kind: 'error', message: `EPAC ${action} failed: ${err?.message || err}` })
    } finally {
      setBusyAction(false)
    }
  }

  return jsxs('div', {
    className: 'my-2 flex flex-col gap-2 rounded-lg border border-(--ui-stroke-tertiary) p-3 text-xs text-foreground',
    children: [
      jsxs('div', {
        className: 'flex items-center justify-between gap-2',
        children: [
          jsxs('div', {
            className: 'flex min-w-0 items-center gap-2',
            children: [
              isRunning
                ? jsx(GlyphSpinner, { className: 'text-(--ui-accent)', spinner: 'braille' })
                : jsx(StatusDot, { tone: statusTone(run.status) }),
              jsx('span', { className: 'truncate font-semibold', children: `EPAC ${run.run_id} · ${run.title}` })
            ]
          }),
          jsxs('div', {
            className: 'flex shrink-0 items-center gap-1.5',
            children: [
              elapsed ? jsx('span', { className: 'text-[11px] text-(--ui-accent)', children: elapsed }) : null,
              jsx(Badge, { variant: 'outline', children: `${run.status} · ${run.phase}` })
            ]
          })
        ]
      }),

      jsx('div', {
        className: 'grid grid-cols-4 gap-1.5',
        children: [
          ['Expert', 'expert'],
          ['Planner', 'planner'],
          ['Actor', 'actor'],
          ['Critic', 'critic']
        ].map(([label, key]) => {
          const on = key === activeStage && (isRunning || run.status === 'ready_for_expert' || run.status === 'awaiting_human')
          return jsxs(
            'div',
            {
              key,
              className: cn(
                'rounded border px-2 py-1',
                on ? 'border-(--ui-accent) bg-(--chrome-action-hover)' : 'border-(--ui-stroke-tertiary)'
              ),
              children: [
                jsx('div', { className: 'text-[10px] uppercase text-(--ui-text-tertiary)', children: label }),
                jsx('div', { className: 'truncate font-medium', children: shortModel(run.stages?.[key]) })
              ]
            },
            key
          )
        })
      }),

      live.last_activity
        ? jsxs('div', {
            className: 'rounded border border-(--ui-stroke-tertiary) px-2 py-1.5 font-mono text-[11px]',
            children: [
              jsx('div', { className: 'text-(--ui-text-secondary)', children: live.last_activity }),
              ...activityTail.slice(1, 4).map((ev, i) =>
                jsx('div', { key: i, className: 'truncate text-[10px] text-(--ui-text-tertiary)', children: `[${ev.stage}] ${ev.text}` }, i)
              )
            ]
          })
        : null,

      jsxs('div', {
        className: 'flex items-center gap-1.5',
        children: [
          jsx(Button, {
            size: 'sm',
            variant: 'secondary',
            onClick: () => host.navigate('/epac'),
            children: 'Open Full Monitor'
          }),
          run.status === 'ready_for_expert'
            ? jsx(Button, { size: 'sm', disabled: busyAction, onClick: () => void doAction('ship'), children: 'Ship' })
            : null,
          isRunning
            ? jsx(Button, { size: 'sm', variant: 'outline', disabled: busyAction, onClick: () => void doAction('abort'), children: 'Stop' })
            : null
        ]
      })
    ]
  })
}

function EpacMonitorView({ wide = false }) {
  const qc = useQueryClient()
  const { data: runs = [], isLoading } = useEpacRuns()
  const [selectedId, setSelectedId] = useState('')
  const [tab, setTab] = useState('live')
  const [steerText, setSteerText] = useState('')
  const [busyAction, setBusyAction] = useState(false)

  const selected = runs.find(r => r.run_id === selectedId) || runs[0] || null
  const isRunning = Boolean(selected && (selected.status === 'running' || selected.background_running))
  const now = useNowTick(isRunning)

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
      host.notify({ kind: 'info', message: `EPAC ${selected.run_id}: ${action} sent` })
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
        description: 'Ask Hermes to use EPAC on a task (or run /epac <guidance>) to watch live stage progress here.'
      })
    })
  }

  const live = selected.live || {}
  const activeStage = activeStageForPhase(selected.phase)
  const stageRows = [
    ['Expert', 'expert'],
    ['Planner', 'planner'],
    ['Actor', 'actor'],
    ['Critic', 'critic']
  ]
  const activityTail = Array.isArray(live.activity_tail) ? [...live.activity_tail].reverse() : []
  const refLog = Array.isArray(selected.refinement_log) ? [...selected.refinement_log].reverse() : []
  const elapsed = isRunning ? formatElapsed(live.stage_started_at_ms, now) : ''

  return jsxs('div', {
    className: cn('flex h-full flex-col gap-2.5 overflow-hidden text-xs text-foreground', wide ? 'max-w-5xl p-5' : 'p-3'),
    children: [
      jsxs('div', {
        className: 'flex items-center gap-1.5 overflow-x-auto pb-1',
        children: runs.slice(0, 8).map(r =>
          jsxs(
            'button',
            {
              key: r.run_id,
              type: 'button',
              onClick: () => setSelectedId(r.run_id),
              className: cn(
                'inline-flex shrink-0 items-center gap-1.5 rounded-md border px-2 py-1 text-[11px] transition-colors',
                r.run_id === selected.run_id
                  ? 'border-(--ui-accent) bg-(--chrome-action-hover) font-medium'
                  : 'border-(--ui-stroke-tertiary) text-(--ui-text-tertiary) hover:text-foreground'
              ),
              children: [
                r.status === 'running' || r.background_running
                  ? jsx(GlyphSpinner, { className: 'text-(--ui-accent)', spinner: 'braille' })
                  : jsx(StatusDot, { tone: statusTone(r.status) }),
                jsx('span', { children: r.run_id })
              ]
            },
            r.run_id
          )
        )
      }),

      jsxs('div', {
        className: 'flex flex-col gap-1 border-b border-(--ui-stroke-tertiary) pb-2',
        children: [
          jsxs('div', {
            className: 'flex items-center justify-between gap-2',
            children: [
              jsx('div', { className: 'truncate text-sm font-semibold', children: selected.title }),
              jsx(Badge, { variant: 'outline', children: `${selected.status} · c${selected.cycle}` })
            ]
          }),
          jsxs('div', {
            className: 'flex flex-wrap items-center gap-2 text-[11px] text-(--ui-text-tertiary)',
            children: [
              jsx('span', { children: `phase: ${selected.phase}` }),
              elapsed ? jsx('span', { className: 'text-(--ui-accent)', children: `elapsed: ${elapsed}` }) : null,
              live.tool_count ? jsx('span', { children: `tools: ${live.tool_count}` }) : null,
              selected.worktree_branch ? jsx('span', { className: 'truncate', children: `branch: ${selected.worktree_branch}` }) : null,
              selected.tokens?.total ? jsx('span', { children: `tokens: ${selected.tokens.total.toLocaleString()}` }) : null
            ]
          })
        ]
      }),

      jsx('div', {
        className: cn('grid gap-1.5', wide ? 'grid-cols-4' : 'grid-cols-2'),
        children: stageRows.map(([label, key]) => {
          const isActive = key === activeStage && (isRunning || selected.status === 'ready_for_expert' || selected.status === 'awaiting_human')
          return jsxs(
            'div',
            {
              key,
              className: cn(
                'rounded-md border px-2 py-1.5',
                isActive ? 'border-(--ui-accent) bg-(--chrome-action-hover)' : 'border-(--ui-stroke-tertiary)'
              ),
              children: [
                jsxs('div', {
                  className: 'flex items-center justify-between text-[10px] uppercase tracking-wider text-(--ui-text-tertiary)',
                  children: [
                    jsx('span', { children: label }),
                    isActive && isRunning ? jsx(GlyphSpinner, { className: 'text-(--ui-accent)', spinner: 'braille' }) : null
                  ]
                }),
                jsx('div', {
                  className: 'truncate font-medium',
                  title: selected.stages?.[key] || '',
                  children: shortModel(selected.stages?.[key])
                })
              ]
            },
            key
          )
        })
      }),

      jsxs('div', {
        className: 'flex items-center gap-1 border-b border-(--ui-stroke-tertiary) pb-1.5',
        children: [
          ['live', 'Live Feed'],
          ['diff', `Diff (${selected.files_changed || 0})`],
          ['plan', 'Plan']
        ].map(([k, lbl]) =>
          jsx(
            'button',
            {
              key: k,
              type: 'button',
              onClick: () => setTab(k),
              className: cn(
                'rounded px-2 py-1 text-[11px] transition-colors',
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

      jsx('div', {
        className: 'flex-1 overflow-y-auto pr-1',
        children:
          tab === 'diff'
            ? jsx('pre', {
                className: 'whitespace-pre-wrap break-all font-mono text-[11px] text-(--ui-text-secondary)',
                children: detailData?.diff || '(No diff captured yet — waiting for Actor pass)'
              })
            : tab === 'plan'
            ? jsx('pre', {
                className: 'whitespace-pre-wrap font-mono text-[11px] text-(--ui-text-secondary)',
                children: detailData?.plan ? JSON.stringify(detailData.plan, null, 2) : '(Planner still drafting plan…)'
              })
            : jsxs('div', {
                className: 'flex flex-col gap-3',
                children: [
                  selected.error
                    ? jsx('div', {
                        className: 'rounded-md border border-destructive/50 bg-destructive/10 p-2 text-[11px] text-destructive',
                        children: selected.error
                      })
                    : null,

                  live.last_activity
                    ? jsxs('div', {
                        className: 'rounded-md border border-(--ui-stroke-tertiary) p-2',
                        children: [
                          jsx('div', { className: 'text-[10px] uppercase text-(--ui-text-tertiary)', children: 'Current Activity' }),
                          jsx('div', { className: 'mt-0.5 font-mono text-[11px]', children: live.last_activity }),
                          live.text_preview
                            ? jsx('div', {
                                className: 'mt-1.5 line-clamp-4 whitespace-pre-wrap text-[11px] text-(--ui-text-tertiary)',
                                children: live.text_preview
                              })
                            : null
                        ]
                      })
                    : null,

                  selected.guidance_checks?.length
                    ? jsxs('div', {
                        className: 'flex flex-col gap-1',
                        children: [
                          jsx('div', { className: 'text-[10px] font-semibold uppercase text-(--ui-text-tertiary)', children: 'Guidance Check' }),
                          ...selected.guidance_checks.map((row, idx) =>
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
                                  jsx('span', { children: `${row.criterion}${row.evidence ? ' — ' + row.evidence : ''}` })
                                ]
                              },
                              idx
                            )
                          )
                        ]
                      })
                    : null,

                  activityTail.length
                    ? jsxs('div', {
                        className: 'flex flex-col gap-1',
                        children: [
                          jsx('div', { className: 'text-[10px] font-semibold uppercase text-(--ui-text-tertiary)', children: 'Live Worker Stream' }),
                          ...activityTail.slice(0, 20).map((ev, idx) =>
                            jsxs(
                              'div',
                              {
                                key: idx,
                                className: 'flex items-baseline gap-1.5 font-mono text-[11px] text-(--ui-text-secondary)',
                                children: [
                                  jsx('span', { className: 'shrink-0 text-[10px] text-(--ui-text-tertiary)', children: `[${ev.stage}]` }),
                                  jsx('span', { className: 'truncate', children: ev.text })
                                ]
                              },
                              idx
                            )
                          )
                        ]
                      })
                    : null,

                  jsxs('div', {
                    className: 'flex flex-col gap-1',
                    children: [
                      jsx('div', { className: 'text-[10px] font-semibold uppercase text-(--ui-text-tertiary)', children: 'Refinement Log' }),
                      ...refLog.slice(0, 15).map((ev, idx) =>
                        jsxs(
                          'div',
                          {
                            key: idx,
                            className: 'text-[11px] text-(--ui-text-secondary)',
                            children: [
                              jsx('span', { className: 'mr-1 text-[10px] text-(--ui-text-tertiary)', children: `[c${ev.cycle} ${ev.stage}]` }),
                              ev.summary
                            ]
                          },
                          idx
                        )
                      )
                    ]
                  })
                ]
              })
      }),

      jsxs('div', {
        className: 'flex flex-col gap-1.5 border-t border-(--ui-stroke-tertiary) pt-2',
        children: [
          jsxs('div', {
            className: 'flex gap-1.5',
            children: [
              jsx(Input, {
                value: steerText,
                onChange: e => setSteerText(e.target.value),
                placeholder: 'Steer with guidance or feedback…',
                className: 'h-7 flex-1 text-xs',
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
                children: 'Steer'
              })
            ]
          }),
          jsxs('div', {
            className: 'flex flex-wrap gap-1.5',
            children: [
              selected.status === 'ready_for_expert'
                ? jsx(Button, { size: 'sm', disabled: busyAction, onClick: () => void runAction('ship'), children: 'Ship' })
                : null,
              selected.status === 'awaiting_human' && selected.human_wait?.stage === 'actor'
                ? jsx(Button, { size: 'sm', disabled: busyAction, onClick: () => void runAction('done'), children: 'Mark Done' })
                : null,
              selected.status !== 'shipped' && selected.status !== 'aborted'
                ? jsx(Button, { size: 'sm', variant: 'outline', disabled: busyAction, onClick: () => void runAction('abort'), children: 'Stop' })
                : null
            ]
          })
        ]
      })
    ]
  })
}

export default {
  id: ID,
  name: 'EPAC Live Monitor',
  register(ctx) {
    // 1. Left Sidebar Nav item ("EPAC") + Full `/epac` page (always visible in sidebar!)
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

    // 2. Inline live transcript directive: `::epac{id="<run_id>"}`
    ctx.register({
      id: 'directive',
      area: TRANSCRIPT_DIRECTIVE_AREA,
      data: {
        name: 'epac',
        render: ({ attrs }) => jsx(InlineEpacDirective, { attrs })
      }
    })

    // 3. Dockable right pane
    ctx.register({
      id: 'pane',
      area: 'panes',
      title: 'EPAC',
      data: { placement: 'right', width: '340px' },
      render: () => jsx(EpacMonitorView, { wide: false })
    })

    // 4. Statusbar chip (when statusbar is shown)
    ctx.register({
      id: 'chip',
      area: 'statusBar.right',
      order: 120,
      render: () => jsx(EpacChip, {})
    })

    // 5. ⌘K Command Palette entry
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
