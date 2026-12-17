import {flushSync} from 'react-dom';
import {registerAtlasTools} from './agent-tools';
import {useCallback, useEffect, useMemo, useRef, useState} from 'react';
import {
  Activity,
  ArrowLeftRight,
  ArrowUpRight,
  ChevronDown,
  ChevronRight,
  Crosshair,
  Eye,
  EyeOff,
  Focus,
  Info,
  Layers3,
  Network,
  Pause,
  RotateCcw,
  RotateCw,
  Scissors,
  Search,
  Sparkles,
  Undo2,
  X,
} from 'lucide-react';
import {Button} from '@/components/ui/button';
import {Badge} from '@/components/ui/badge';
import {Slider} from '@/components/ui/slider';
import {Switch} from '@/components/ui/switch';
import {Sheet, SheetContent, SheetTitle, SheetDescription} from '@/components/ui/sheet';
import {Combobox, ComboboxInput, ComboboxContent, ComboboxList, ComboboxItem, ComboboxEmpty} from '@/components/ui/combobox';
import AnatomyScene from './scene';
import {
  DEFAULT_VISIBLE,
  SYSTEMS,
  EXPLANATIONS,
  explanation,
  type Atlas,
  type Concept,
  type SceneState,
  type SystemId,
  type View,
} from './anatomy';
import {
  DEFAULT_CLIPPING,
  getConceptMeta,
  getConceptZh,
  getPartMeta,
  getPartZh,
  resolveConceptElements,
  searchTrilingualConcepts,
  type ClippingState,
  type MedicalKB,
} from './medical-kb';

const initial: SceneState = {
  explode: 0,
  visible: DEFAULT_VISIBLE,
  selected: [],
  isolate: false,
  view: 'three-quarter',
  rotate: false,
  reset: 0,
  hiddenParts: [],
  ghostSystems: [],
  xrayOthers: false,
  peelMode: false,
  focusRequest: 0,
  relatedBones: [],
  relatedArteries: [],
  relatedNerves: [],
  clipping: DEFAULT_CLIPPING,
};

type ClipKey = keyof ClippingState;
const CLIP_AXES: {key: ClipKey; label: string; sub: string}[] = [
  {key: 'sagittal', label: '矢状面', sub: '左右剖切 (X)'},
  {key: 'coronal', label: '冠状面', sub: '前后剖切 (Z)'},
  {key: 'transverse', label: '横断面', sub: '上下剖切 (Y)'},
];

export default function Home() {
  const detailTitle = useRef<HTMLHeadingElement>(null);
  const [atlas, setAtlas] = useState<Atlas | null>(null);
  const [kb, setKb] = useState<MedicalKB | null>(null);
  const [state, setState] = useState<SceneState>(initial);
  const [progress, setProgress] = useState(0);
  const [error, setError] = useState('');
  const [panel, setPanel] = useState<'layers' | 'search' | 'clip' | null>(null);
  const [expandedSystem, setExpandedSystem] = useState<SystemId | null>(null);
  const [systemFilter, setSystemFilter] = useState('');
  const [details, setDetails] = useState(false);
  const [about, setAbout] = useState(false);
  const [query, setQuery] = useState('');
  const [chosen, setChosen] = useState<Concept | null>(null);
  const [activeRelMode, setActiveRelMode] = useState<'none' | 'all' | 'bones' | 'arteries' | 'nerves'>('none');

  useEffect(() => {
    const abort = new AbortController();
    setProgress(0);
    setError('');
    setAtlas(null);
    setChosen(null);
    setDetails(false);
    setState({...initial, visible: DEFAULT_VISIBLE});

    fetch(`${import.meta.env.BASE_URL}models/atlas.json`, {signal: abort.signal})
      .then(r => {
        if (!r.ok) throw new Error('无法加载解剖结构目录。');
        return r.json();
      })
      .then(data => setAtlas(data as Atlas))
      .catch(e => {
        if (e.name !== 'AbortError') setError(e.message);
      });

    fetch(`${import.meta.env.BASE_URL}models/medical-kb.json`, {signal: abort.signal})
      .then(r => (r.ok ? r.json() : null))
      .then(data => {
        if (data) setKb(data as MedicalKB);
      })
      .catch(() => {});

    return () => abort.abort();
  }, []);

  const undoPeel = useCallback(() => {
    setState(s => {
      const hidden = s.hiddenParts ?? [];
      if (hidden.length === 0) return s;
      return {...s, hiddenParts: hidden.slice(0, -1)};
    });
  }, []);

  useEffect(() => {
    const key = (e: KeyboardEvent) => {
      const typing = e.target instanceof HTMLInputElement || e.target instanceof HTMLTextAreaElement;
      if (typing) return;
      if (e.key === '/') {
        e.preventDefault();
        setPanel('search');
        setDetails(false);
      } else if (e.key === 'p' || e.key === 'P') {
        e.preventDefault();
        setState(s => ({...s, peelMode: !s.peelMode}));
      } else if (e.key === 'x' || e.key === 'X') {
        e.preventDefault();
        setState(s => ({...s, xrayOthers: !s.xrayOthers}));
      } else if (e.key === 'c' || e.key === 'C') {
        e.preventDefault();
        setPanel(p => (p === 'clip' ? null : 'clip'));
      } else if ((e.metaKey || e.ctrlKey) && (e.key === 'z' || e.key === 'Z')) {
        e.preventDefault();
        undoPeel();
      } else if (e.key === 'Escape') {
        setPanel(null);
        setState(s => (s.peelMode ? {...s, peelMode: false} : s));
      }
    };
    window.addEventListener('keydown', key);
    return () => window.removeEventListener('keydown', key);
  }, [undoPeel]);

  const parts = useMemo(() => new Map(atlas?.parts.map(p => [p.id, p])), [atlas]);
  const conceptsById = useMemo(() => new Map(atlas?.concepts.map(c => [c.id, c])), [atlas]);
  const counts = useMemo(
    () => Object.fromEntries(SYSTEMS.map(s => [s.id, atlas?.parts.filter(p => p.system === s.id).length ?? 0])),
    [atlas],
  );
  const activeSystems = SYSTEMS.filter(s => counts[s.id] > 0);
  const selectedParts = state.selected.map(id => parts.get(id)).filter((p): p is NonNullable<typeof p> => !!p);
  const selected = selectedParts[0];
  const system = SYSTEMS.find(s => s.id === selected?.system);
  const hiddenSet = useMemo(() => new Set(state.hiddenParts ?? []), [state.hiddenParts]);

  const visibleCount = useMemo(() => {
    if (!atlas) return 0;
    const relSet = new Set([...(state.relatedBones ?? []), ...(state.relatedArteries ?? []), ...(state.relatedNerves ?? [])]);
    return atlas.parts.filter(p => {
      if (hiddenSet.has(p.id)) return false;
      const hi = state.selected.includes(p.id) || relSet.has(p.id);
      return state.isolate ? hi : state.visible.includes(p.system) || hi;
    }).length;
  }, [atlas, state, hiddenSet]);

  const results = useMemo(() => {
    if (!atlas) return [];
    return searchTrilingualConcepts(atlas, kb, query);
  }, [atlas, kb, query]);

  const expandedSystemParts = useMemo(() => {
    if (!atlas || !expandedSystem) return [];
    const term = systemFilter.toLowerCase().trim();
    return atlas.parts
      .filter(p => {
        if (p.system !== expandedSystem) return false;
        if (!term) return true;
        const m = getPartMeta(p, kb);
        return (
          m.zh.toLowerCase().includes(term) ||
          m.en.toLowerCase().includes(term) ||
          m.la.toLowerCase().includes(term) ||
          p.name.toLowerCase().includes(term)
        );
      })
      .slice(0, 80);
  }, [atlas, kb, expandedSystem, systemFilter]);

  const clearRelations = () => {
    setActiveRelMode('none');
    setState(s => ({...s, relatedBones: [], relatedArteries: [], relatedNerves: []}));
  };

  const choose = useCallback(
    (c: Concept, autoFocus = true) => {
      setChosen(c);
      setActiveRelMode('none');
      setState(s => ({
        ...s,
        selected: c.elements,
        hiddenParts: (s.hiddenParts ?? []).filter(id => !c.elements.includes(id)),
        relatedBones: [],
        relatedArteries: [],
        relatedNerves: [],
        isolate: false,
        rotate: false,
        focusRequest: autoFocus ? (s.focusRequest ?? 0) + 1 : s.focusRequest,
      }));
      setDetails(true);
      setPanel(null);
    },
    [],
  );

  useEffect(() => {
    if (!atlas) return;
    return registerAtlasTools(atlas, c => flushSync(() => choose(c)));
  }, [atlas, choose]);

  const choosePart = useCallback(
    (id: string, autoFocus = false) => {
      const p = parts.get(id);
      if (!p) return;
      const concept = conceptsById.get(p.conceptId);
      setChosen(concept ? {...concept, elements: [id]} : {id: p.conceptId, name: p.name, elements: [id]});
      setActiveRelMode('none');
      setState(s => ({
        ...s,
        selected: [id],
        hiddenParts: (s.hiddenParts ?? []).filter(hid => hid !== id),
        relatedBones: [],
        relatedArteries: [],
        relatedNerves: [],
        isolate: false,
        rotate: false,
        focusRequest: autoFocus ? (s.focusRequest ?? 0) + 1 : s.focusRequest,
      }));
      setDetails(true);
      setPanel(null);
    },
    [parts, conceptsById],
  );

  const handlePeelPart = useCallback((id: string) => {
    setState(s => {
      const prev = s.hiddenParts ?? [];
      if (prev.includes(id)) return s;
      return {
        ...s,
        hiddenParts: [...prev, id],
        selected: s.selected.filter(x => x !== id),
      };
    });
  }, []);

  const toggle = (id: SystemId) => {
    setDetails(false);
    setState(s => ({
      ...s,
      selected: [],
      relatedBones: [],
      relatedArteries: [],
      relatedNerves: [],
      isolate: false,
      visible: s.visible.includes(id) ? s.visible.filter(x => x !== id) : [...s.visible, id],
    }));
  };

  const toggleGhostSystem = (id: SystemId) => {
    setState(s => {
      const prev = s.ghostSystems ?? [];
      const next = prev.includes(id) ? prev.filter(x => x !== id) : [...prev, id];
      const vis = s.visible.includes(id) ? s.visible : [...s.visible, id];
      return {...s, visible: vis, ghostSystems: next};
    });
  };

  const updateClip = (axis: ClipKey, patch: Partial<ClippingState[ClipKey]>) => {
    setState(s => {
      const curr = s.clipping ?? DEFAULT_CLIPPING;
      return {
        ...s,
        clipping: {
          ...curr,
          [axis]: {...curr[axis], ...patch},
        },
      };
    });
  };

  const activeClipCount = useMemo(() => {
    const c = state.clipping ?? DEFAULT_CLIPPING;
    return [c.sagittal, c.coronal, c.transverse].filter(x => x.enabled).length;
  }, [state.clipping]);

  const chosenMeta = useMemo(() => getConceptMeta(chosen?.id, kb), [chosen, kb]);
  const chosenDisplayZh = useMemo(() => {
    if (!chosen) return '';
    if (selected && state.selected.length === 1) return getPartZh(selected, kb);
    return getConceptZh(chosen, kb);
  }, [chosen, selected, state.selected.length, kb]);

  const applyRelationHighlight = (mode: 'all' | 'bones' | 'arteries' | 'nerves') => {
    if (!atlas || !chosenMeta?.links) return;
    if (activeRelMode === mode) {
      clearRelations();
      return;
    }
    const links = chosenMeta.links;
    const boneEls = mode === 'all' || mode === 'bones' ? resolveConceptElements(atlas, links.bones) : [];
    const artEls = mode === 'all' || mode === 'arteries' ? resolveConceptElements(atlas, links.arteries) : [];
    const nerveEls =
      mode === 'all' || mode === 'nerves'
        ? resolveConceptElements(atlas, [...(links.nerves ?? []), ...(links.muscles ?? []), ...(links.organs ?? [])])
        : [];

    setActiveRelMode(mode);
    setState(s => ({
      ...s,
      relatedBones: boneEls,
      relatedArteries: artEls,
      relatedNerves: nerveEls,
      xrayOthers: true,
      isolate: false,
      focusRequest: (s.focusRequest ?? 0) + 1,
    }));
  };

  const reset = () => {
    setState(s => ({...initial, visible: DEFAULT_VISIBLE, reset: s.reset + 1}));
    setChosen(null);
    setDetails(false);
    setPanel(null);
    setActiveRelMode('none');
  };

  const openPanel = (next: 'layers' | 'search' | 'clip') => {
    if (next !== 'clip') setDetails(false);
    setPanel(p => (p === next ? null : next));
  };

  const hiddenCount = state.hiddenParts?.length ?? 0;

  return (
    <main className="studio">
      {atlas && (
        <AnatomyScene
          atlas={atlas}
          kb={kb}
          state={{...state, inspectorOpen: details && selectedParts.length > 0}}
          onSelect={id => choosePart(id, false)}
          onPeel={handlePeelPart}
          onProgress={n => {
            setProgress(n);
            if (n === 100) setError('');
          }}
          onError={setError}
        />
      )}
      <div className="vignette" />

      <header className="identity">
        <div className="eyebrow">
          <span className="status-dot" /> 精密三维人体解剖工作台
        </div>
        <h1>
          人体图谱<Badge variant="outline" className="edition">PRO · TA2</Badge>
        </h1>
        <div className="identity-meta">
          {atlas ? atlas.parts.length.toLocaleString() : '2,234'} 个结构 <span>·</span> 中/英/拉三语 <span>·</span> 剖切/剥离/透视
        </div>
      </header>

      <nav className="top-actions" aria-label="探索面板">
        <Button
          variant="ghost"
          className={panel === 'search' ? 'active' : ''}
          onClick={() => openPanel('search')}
          aria-label="三语搜索解剖结构"
        >
          <Search size={17} />
          <span>三语检索</span>
          <kbd>/</kbd>
        </Button>
        <Button
          variant="ghost"
          className={panel === 'clip' || activeClipCount > 0 ? 'active' : ''}
          onClick={() => openPanel('clip')}
          title="实时三轴剖切平面 (快捷键 C)"
        >
          <Scissors size={17} />
          <span>剖切{activeClipCount > 0 ? ` (${activeClipCount})` : ''}</span>
        </Button>
        <Button
          variant="ghost"
          className={state.peelMode ? 'active peel-active' : ''}
          onClick={() => setState(s => ({...s, peelMode: !s.peelMode}))}
          title="洋葱式逐层剥离模式 (快捷键 P)"
        >
          <EyeOff size={17} />
          <span>剥离{hiddenCount > 0 ? ` (${hiddenCount})` : ''}</span>
        </Button>
        <Button
          variant="ghost"
          className={state.xrayOthers ? 'active' : ''}
          onClick={() => setState(s => ({...s, xrayOthers: !s.xrayOthers}))}
          title="幽灵透视周围结构 (快捷键 X)"
        >
          <Eye size={17} />
          <span>幽灵</span>
        </Button>
        <Button
          variant="ghost"
          className="icon-button"
          aria-label="关于本图谱"
          onClick={() => {
            setDetails(false);
            setPanel(null);
            setAbout(true);
          }}
        >
          <Info size={18} />
        </Button>
      </nav>

      {/* Floating Peel Status Bar */}
      {(state.peelMode || hiddenCount > 0) && (
        <div className="peel-banner glass" role="status">
          <span className={`peel-dot ${state.peelMode ? 'live' : ''}`} />
          <span>
            {state.peelMode ? '逐层剥离模式：点击任意组织即剥离（Shift+点击查看）' : `已剥离隐藏 ${hiddenCount} 个结构`}
          </span>
          {hiddenCount > 0 && (
            <>
              <Button variant="ghost" className="peel-btn" onClick={undoPeel} title="撤销上一步剥离 (Ctrl+Z)">
                <Undo2 size={14} /> 撤销 ({hiddenCount})
              </Button>
              <Button
                variant="ghost"
                className="peel-btn"
                onClick={() => setState(s => ({...s, hiddenParts: []}))}
              >
                全部复原
              </Button>
            </>
          )}
          {state.peelMode && (
            <Button
              variant="ghost"
              className="peel-btn peel-done"
              onClick={() => setState(s => ({...s, peelMode: false}))}
            >
              退出剥离
            </Button>
          )}
        </div>
      )}

      {/* Left Panel: Systems & Expandable Structure Tree */}
      <section className={`layers-panel glass ${panel === 'layers' ? 'mobile-open' : ''}`} aria-label="解剖层次">
        <div className="panel-heading">
          <span>解剖系统与结构树</span>
          <Button variant="ghost" className="mobile-only icon-button" onClick={() => setPanel(null)} aria-label="关闭系统面板">
            <X size={18} />
          </Button>
          <Badge variant="secondary" className="desktop-only small-number">
            {activeSystems.length}
          </Badge>
        </div>

        <div className="layer-presets">
          <Button
            variant="ghost"
            aria-pressed={activeSystems.every(x => state.visible.includes(x.id))}
            onClick={() => setState(s => ({...s, selected: [], isolate: false, ghostSystems: [], visible: activeSystems.map(x => x.id)}))}
          >
            全身
          </Button>
          <Button
            variant="ghost"
            aria-pressed={state.visible.length === 1 && state.visible[0] === 'skeletal'}
            onClick={() => setState(s => ({...s, selected: [], isolate: false, ghostSystems: [], visible: ['skeletal']}))}
          >
            骨骼
          </Button>
          <Button
            variant="ghost"
            aria-pressed={state.visible.length === 3 && ['skeletal', 'muscular', 'connective'].every(id => state.visible.includes(id as SystemId))}
            onClick={() => setState(s => ({...s, selected: [], isolate: false, ghostSystems: [], visible: ['skeletal', 'muscular', 'connective']}))}
          >
            肌骨
          </Button>
          <Button
            variant="ghost"
            aria-pressed={state.visible.length === 4 && ['cardiac', 'arterial', 'venous', 'nervous'].every(id => state.visible.includes(id as SystemId))}
            onClick={() => setState(s => ({...s, selected: [], isolate: false, ghostSystems: [], visible: ['cardiac', 'arterial', 'venous', 'nervous']}))}
          >
            脉管神经
          </Button>
          <Button
            variant="ghost"
            onClick={() =>
              setState(s => ({
                ...s,
                selected: [],
                isolate: false,
                ghostSystems: [],
                visible: ['cardiac', 'respiratory', 'digestive', 'urinary', 'endocrine', 'reproductive'],
              }))
            }
          >
            内脏
          </Button>
        </div>

        <div className="system-list">
          {activeSystems.map(s => {
            const isVis = state.visible.includes(s.id);
            const isGhost = (state.ghostSystems ?? []).includes(s.id);
            const isExp = expandedSystem === s.id;
            return (
              <div key={s.id} className="system-group">
                <div className={`system-row ${isVis ? 'enabled' : ''}`}>
                  <Button
                    variant="ghost"
                    className="system-expand"
                    aria-label={`展开${s.name}结构列表`}
                    onClick={() => {
                      setExpandedSystem(isExp ? null : s.id);
                      setSystemFilter('');
                    }}
                  >
                    {isExp ? <ChevronDown size={13} /> : <ChevronRight size={13} />}
                  </Button>
                  <Button
                    variant="ghost"
                    className="system-name"
                    title={`点击展开或双控 ${s.name}`}
                    onClick={() => {
                      setExpandedSystem(isExp ? null : s.id);
                      setSystemFilter('');
                    }}
                  >
                    <span className="system-dot" style={{background: s.color}} />
                    {s.name}
                    <span className="system-count">{counts[s.id]}</span>
                  </Button>
                  <Button
                    variant="ghost"
                    className={`ghost-toggle ${isGhost ? 'active' : ''}`}
                    title={isGhost ? `恢复${s.name}实心显示` : `将${s.name}设为幽灵透视`}
                    onClick={() => toggleGhostSystem(s.id)}
                  >
                    <Eye size={13} />
                  </Button>
                  <Switch checked={isVis} onCheckedChange={() => toggle(s.id)} aria-label={`显示${s.name}`} />
                </div>

                {isExp && (
                  <div className="system-sublist">
                    <input
                      className="sublist-filter"
                      placeholder={`筛选${s.name}（中/英/拉）…`}
                      value={systemFilter}
                      onChange={e => setSystemFilter(e.target.value)}
                    />
                    <div className="sublist-items">
                      {expandedSystemParts.map(p => {
                        const meta = getPartMeta(p, kb);
                        const isPeeled = hiddenSet.has(p.id);
                        return (
                          <button
                            key={p.id}
                            className={`sublist-item ${state.selected.includes(p.id) ? 'selected' : ''} ${isPeeled ? 'peeled' : ''}`}
                            onClick={() => choosePart(p.id, true)}
                          >
                            <span className="sublist-zh">{meta.zh}</span>
                            {meta.en && <span className="sublist-en">{meta.en}</span>}
                          </button>
                        );
                      })}
                      {expandedSystemParts.length === 0 && <div className="sublist-empty">无匹配结构</div>}
                    </div>
                  </div>
                )}
              </div>
            );
          })}
        </div>

        <div className="panel-foot">
          <span>显示 {visibleCount.toLocaleString()} 个结构</span>
          <Button
            variant="ghost"
            onClick={() => setState(s => ({...s, visible: [], selected: [], isolate: false, ghostSystems: []}))}
          >
            全部隐藏
          </Button>
        </div>
      </section>

      {/* Real-time 3-Axis Clipping Panel */}
      {panel === 'clip' && (
        <section className="clip-panel glass" aria-label="实时三维解剖剖切">
          <div className="panel-heading">
            <span>三维实时剖切</span>
            <Button variant="ghost" className="icon-button" onClick={() => setPanel(null)} aria-label="关闭剖切面板">
              <X size={18} />
            </Button>
          </div>
          <p className="clip-hint">开启任意剖切面以观察深层内脏、骨髓腔及血管截面；切开后可直接点击内部结构。</p>
          <div className="clip-axes">
            {CLIP_AXES.map(({key, label, sub}) => {
              const axis = (state.clipping ?? DEFAULT_CLIPPING)[key];
              return (
                <div key={key} className={`clip-axis ${axis.enabled ? 'enabled' : ''}`}>
                  <div className="clip-axis-head">
                    <div>
                      <strong>{label}</strong>
                      <span>{sub}</span>
                    </div>
                    <div className="clip-axis-controls">
                      <Button
                        variant="ghost"
                        className="clip-flip"
                        disabled={!axis.enabled}
                        title="翻转剖切保留侧"
                        onClick={() => updateClip(key, {flip: !axis.flip})}
                      >
                        <ArrowLeftRight size={13} /> 翻转
                      </Button>
                      <Switch
                        checked={axis.enabled}
                        onCheckedChange={checked => updateClip(key, {enabled: checked})}
                        aria-label={`启用${label}剖切`}
                      />
                    </div>
                  </div>
                  {axis.enabled && (
                    <div className="clip-slider-row">
                      <Slider
                        min={0}
                        max={100}
                        step={0.5}
                        value={[axis.pos * 100]}
                        onValueChange={v => updateClip(key, {pos: (Array.isArray(v) ? v[0] : v) / 100})}
                      />
                      <span className="small-number">{Math.round(axis.pos * 100)}%</span>
                    </div>
                  )}
                </div>
              );
            })}
          </div>
          <div className="panel-foot">
            <span>已激活 {activeClipCount} 个剖切面</span>
            <Button variant="ghost" onClick={() => setState(s => ({...s, clipping: DEFAULT_CLIPPING}))}>
              重置剖切
            </Button>
          </div>
        </section>
      )}

      {/* Trilingual Search Panel */}
      {panel === 'search' && (
        <section className="search-panel glass" aria-label="三语查找解剖结构">
          <div className="panel-heading">
            <span>权威三语检索（中 / 英 / 拉丁 / TA2）</span>
            <Button variant="ghost" className="icon-button" onClick={() => setPanel(null)} aria-label="关闭搜索">
              <X size={18} />
            </Button>
          </div>
          <Combobox<Concept>
            items={results}
            value={null}
            onValueChange={value => {
              if (value) choose(value, true);
            }}
            inputValue={query}
            onInputValueChange={setQuery}
            itemToStringLabel={c => getConceptZh(c, kb)}
            filter={null}
            open
            onOpenChange={open => {
              if (!open) setPanel(null);
            }}
          >
            <ComboboxInput
              autoFocus
              placeholder="搜中文/英文/拉丁/TA2：如 肱二头肌、femur、Cor、TA2:3932…"
              aria-label="三语搜索解剖结构"
              showTrigger={false}
            />
            <ComboboxContent className="anatomy-search-results">
              <ComboboxEmpty>没有找到匹配的结构。</ComboboxEmpty>
              <ComboboxList>
                {(c: Concept) => {
                  const meta = getConceptMeta(c.id, kb);
                  const zh = getConceptZh(c, kb);
                  return (
                    <ComboboxItem key={c.id} value={c} className="trilingual-result-item">
                      <div className="search-result-main">
                        <span className="search-result-name">
                          {zh}
                          {meta?.med && <span className="clinical-dot" title="含起止点/支配/血供详解与3D联动" />}
                        </span>
                        {(meta?.en || meta?.la) && (
                          <span className="search-result-sub">
                            {meta.en}
                            {meta.la ? ` · ${meta.la}` : ''}
                          </span>
                        )}
                      </div>
                      <span className="small-number">{meta?.ta2 ?? `${c.elements.length} 结构`}</span>
                    </ComboboxItem>
                  );
                }}
              </ComboboxList>
            </ComboboxContent>
          </Combobox>
          <p className="search-note">
            {query
              ? '支持中文、英文、TA2 拉丁文及 FMA/TA2 编号；带绿点条目含详细医学起止点与 3D 关联图谱。'
              : '精选含完整起止点、血供及 3D 联动关系的核心临床结构，可直接点击体验。'}
          </p>
        </section>
      )}

      {/* Right Floating View Controls */}
      <nav className="view-controls glass" aria-label="视角控制">
        {(['three-quarter', 'front', 'side', 'back'] as View[]).map((v, i) => (
          <Button
            variant="ghost"
            key={v}
            className={state.view === v ? 'active' : ''}
            aria-pressed={state.view === v}
            disabled={state.explode > 0.8 && v !== 'front'}
            onClick={() => setState(s => ({...s, view: v, reset: s.reset + 1, rotate: false}))}
            title={['三分之四视角', '正面视角', '侧面视角', '背面视角'][i]}
            aria-label={['三分之四视角', '正面视角', '侧面视角', '背面视角'][i]}
          >
            <span>{['¾', '前', '侧', '后'][i]}</span>
          </Button>
        ))}
        <i />
        <Button
          variant="ghost"
          disabled={state.explode >= 0.4}
          aria-label={state.rotate ? '暂停旋转' : '旋转人体'}
          title="自动旋转"
          className={state.rotate ? 'active' : ''}
          onClick={() => setState(s => ({...s, rotate: !s.rotate}))}
        >
          {state.rotate ? <Pause size={17} /> : <RotateCw size={18} />}
        </Button>
        <Button variant="ghost" aria-label="重置视角和图层" title="重置全部" onClick={reset}>
          <RotateCcw size={17} />
        </Button>
      </nav>

      <div className="scene-caption">
        <span className="caption-line" />
        <span>
          {state.isolate
            ? chosenDisplayZh || '选定结构'
            : activeClipCount > 0
              ? `实时剖切视图（${activeClipCount} 切面）`
              : state.explode > 0.95
                ? '解剖结构总览'
                : state.explode > 0.05
                  ? '分离显示的结构'
                  : '成年男性 · 精密三维解剖'}
        </span>
        <span className="caption-line" />
      </div>

      {/* Bottom Dock */}
      <div className="bottom-dock glass">
        <Button variant="ghost" className="mobile-only dock-layers" onClick={() => openPanel('layers')} aria-label="打开系统图层">
          <Layers3 size={20} />
          <span>系统</span>
        </Button>
        <div className="explode-control">
          <div className="explode-label">
            <label id="explode-label">展开解剖结构</label>
            <output>
              {Math.round(state.explode * 100)}
              <span>%</span>
            </output>
          </div>
          <Slider
            aria-labelledby="explode-label"
            min={0}
            max={100}
            step={1}
            value={[state.explode * 100]}
            onValueChange={v =>
              setState(s => ({
                ...s,
                explode: (Array.isArray(v) ? v[0] : v) / 100,
                view: (Array.isArray(v) ? v[0] : v) > 80 ? 'front' : s.view,
                rotate: false,
              }))
            }
          />
          <div className="slider-endpoints">
            <span>组合状态</span>
            <span>显示全部结构</span>
          </div>
        </div>
        <Button variant="ghost" className="dock-reset" onClick={reset} aria-label="组合并重置">
          <RotateCcw size={18} />
          <span>重置</span>
        </Button>
      </div>

      <footer className="studio-footer">
        <span>
          {state.explode > 0.8 ? '拖动平移' : '拖动旋转'} <b>·</b> 滚轮缩放 <b>·</b> 快捷键：`/` 搜索 · `C` 剖切 · `P` 剥离 · `X` 幽灵
        </span>
        <Button
          variant="ghost"
          onClick={() => {
            setDetails(false);
            setPanel(null);
            setAbout(true);
          }}
        >
          来源与致谢 <ArrowUpRight size={12} />
        </Button>
      </footer>

      {progress < 100 && !error && (
        <div className="loading glass" role="status">
          <Activity size={18} />
          <div>
            <strong>正在加载高精度解剖模型</strong>
            <span>
              {progress}% · {atlas?.parts.length.toLocaleString() ?? '2,234'} 个结构 · 228 万三角面
            </span>
            <div className="loading-track">
              <i style={{width: `${progress}%`}} />
            </div>
          </div>
        </div>
      )}

      {error && (
        <div className="loading glass error" role="alert">
          <p>{error}</p>
          <Button variant="ghost" onClick={() => location.reload()}>
            重新加载
          </Button>
        </div>
      )}

      {/* Right Medical Inspector Sheet */}
      <Sheet open={details && selectedParts.length > 0} modal={false} disablePointerDismissal onOpenChange={setDetails}>
        <SheetContent
          initialFocus={detailTitle}
          className={`detail-sheet glass ${state.isolate ? 'is-isolated' : ''}`}
          showCloseButton={true}
        >
          <div className="detail-header">
            <div className="detail-accent" style={{background: system?.color}} />
            <div className="eyebrow">{system?.name ?? '解剖结构'}</div>
            <SheetTitle ref={detailTitle} tabIndex={-1} className="structure-title">
              {chosenDisplayZh}
            </SheetTitle>
            {chosenMeta?.en && <div className="trilingual-en">{chosenMeta.en}</div>}
            {chosenMeta?.la && <div className="trilingual-la">{chosenMeta.la}</div>}
            <div className="id-badges">
              {chosenMeta?.ta2 && <Badge variant="secondary">{chosenMeta.ta2}</Badge>}
              {chosen?.id && <Badge variant="outline">{chosen.id}</Badge>}
            </div>
          </div>

          <div className="detail-scroll" key={`${chosen?.id}-${state.isolate}`}>
            {/* 3D Anatomical Relationship Linking Controls */}
            {chosenMeta?.links && Object.keys(chosenMeta.links).length > 0 && (
              <div className="relation-card">
                <div className="relation-head">
                  <Network size={14} />
                  <strong>3D 解剖关系联动</strong>
                </div>
                <div className="relation-buttons">
                  <Button
                    variant="ghost"
                    className={`rel-btn rel-all ${activeRelMode === 'all' ? 'active' : ''}`}
                    onClick={() => applyRelationHighlight('all')}
                  >
                    <Sparkles size={13} /> 一键全关联 + 幽灵透视
                  </Button>
                  {chosenMeta.links.bones && chosenMeta.links.bones.length > 0 && (
                    <Button
                      variant="ghost"
                      className={`rel-btn rel-bone ${activeRelMode === 'bones' ? 'active' : ''}`}
                      onClick={() => applyRelationHighlight('bones')}
                    >
                      <span className="legend-dot bone" /> 附着骨骼
                    </Button>
                  )}
                  {chosenMeta.links.arteries && chosenMeta.links.arteries.length > 0 && (
                    <Button
                      variant="ghost"
                      className={`rel-btn rel-art ${activeRelMode === 'arteries' ? 'active' : ''}`}
                      onClick={() => applyRelationHighlight('arteries')}
                    >
                      <span className="legend-dot artery" /> 供血动脉
                    </Button>
                  )}
                  {((chosenMeta.links.nerves?.length ?? 0) +
                    (chosenMeta.links.muscles?.length ?? 0) +
                    (chosenMeta.links.organs?.length ?? 0)) > 0 && (
                    <Button
                      variant="ghost"
                      className={`rel-btn rel-nerve ${activeRelMode === 'nerves' ? 'active' : ''}`}
                      onClick={() => applyRelationHighlight('nerves')}
                    >
                      <span className="legend-dot nerve" /> 关联神经 / 肌群
                    </Button>
                  )}
                </div>
                {activeRelMode !== 'none' && (
                  <div className="relation-legend">
                    <span><i className="legend-dot primary" />当前主体</span>
                    <span><i className="legend-dot bone" />骨骼</span>
                    <span><i className="legend-dot artery" />供血动脉</span>
                    <span><i className="legend-dot nerve" />神经/协同肌</span>
                  </div>
                )}
              </div>
            )}

            {/* Structured Clinical Anatomy Card */}
            {chosenMeta?.med ? (
              <div className="clinical-card">
                <div className="clinical-row">
                  <span className="clinical-label">起点 / 位置</span>
                  <p>{chosenMeta.med.origin}</p>
                </div>
                <div className="clinical-row">
                  <span className="clinical-label">止点 / 结构</span>
                  <p>{chosenMeta.med.insertion}</p>
                </div>
                <div className="clinical-row">
                  <span className="clinical-label">神经支配</span>
                  <p>{chosenMeta.med.innervation}</p>
                </div>
                <div className="clinical-row">
                  <span className="clinical-label">动脉血供</span>
                  <p>{chosenMeta.med.bloodSupply}</p>
                </div>
                <div className="clinical-row">
                  <span className="clinical-label">主要功能</span>
                  <p>{chosenMeta.med.action}</p>
                </div>
                <div className="clinical-row">
                  <span className="clinical-label">骨性标志 / 毗邻</span>
                  <p>{chosenMeta.med.landmarks}</p>
                </div>
                <div className="clinical-row clinical-highlight">
                  <span className="clinical-label">临床要点</span>
                  <p>{chosenMeta.med.clinical}</p>
                </div>
              </div>
            ) : (
              <>
                <SheetDescription className="structure-description">
                  {chosen && selected ? explanation(chosenDisplayZh, selected.system) : ''}
                </SheetDescription>
                {chosen && !EXPLANATIONS[chosen.name.toLowerCase()] && (
                  <span className="context-note">系统概览 · 术语映射来自 BodyParts3D FMA 与 TA2 标准库</span>
                )}
              </>
            )}

            <div className="structure-meta">
              <span>
                图谱编号<strong>{chosen?.id}</strong>
              </span>
              <span>
                选中网格数<strong>{state.selected.length.toLocaleString()}</strong>
              </span>
            </div>

            {selectedParts.length > 1 && (
              <div className="member-list">
                <h3>包含的子结构</h3>
                {selectedParts.slice(0, 50).map(p => {
                  const pm = getPartMeta(p, kb);
                  return (
                    <Button variant="ghost" key={p.id} onClick={() => choosePart(p.id, true)}>
                      <span>{pm.zh}</span>
                      <ChevronRight size={14} />
                    </Button>
                  );
                })}
                {selectedParts.length > 50 && <p>另有 {selectedParts.length - 50} 个三维结构。</p>}
              </div>
            )}

            <a className="source-link" href="https://lifesciencedb.jp/bp3d/" target="_blank" rel="noreferrer">
              查看 BodyParts3D 原始解剖来源 <ArrowUpRight size={14} />
            </a>
          </div>

          <div className="detail-actions">
            <div className="detail-action-row">
              <Button
                className="secondary-solid"
                onClick={() => setState(s => ({...s, focusRequest: (s.focusRequest ?? 0) + 1, isolate: false}))}
              >
                <Crosshair size={15} /> 聚焦视角
              </Button>
              <Button
                className={`primary-action ${state.isolate ? 'active' : ''}`}
                onClick={() => setState(s => ({...s, isolate: !s.isolate, explode: 0}))}
              >
                <Focus size={16} />
                {state.isolate ? '显示周围' : '孤立显示'}
              </Button>
            </div>
            <div className="detail-action-row">
              <Button
                variant="ghost"
                className={`secondary-action ${state.xrayOthers ? 'active-chip' : ''}`}
                onClick={() => setState(s => ({...s, xrayOthers: !s.xrayOthers, isolate: false}))}
              >
                <Eye size={14} /> {state.xrayOthers ? '取消幽灵' : '幽灵周围'}
              </Button>
              <Button
                variant="ghost"
                className="secondary-action"
                onClick={() => {
                  const toHide = state.selected;
                  setState(s => ({
                    ...s,
                    hiddenParts: [...(s.hiddenParts ?? []), ...toHide.filter(id => !(s.hiddenParts ?? []).includes(id))],
                    selected: [],
                    relatedBones: [],
                    relatedArteries: [],
                    relatedNerves: [],
                    isolate: false,
                  }));
                  setDetails(false);
                }}
              >
                <EyeOff size={14} /> 剥离隐藏
              </Button>
              <Button
                variant="ghost"
                className="secondary-action"
                onClick={() => {
                  setActiveRelMode('none');
                  setState(s => ({
                    ...s,
                    selected: [],
                    relatedBones: [],
                    relatedArteries: [],
                    relatedNerves: [],
                    isolate: false,
                  }));
                  setDetails(false);
                }}
              >
                清除选择
              </Button>
            </div>
          </div>
        </SheetContent>
      </Sheet>

      {/* About / Attribution Sheet */}
      <Sheet open={about} onOpenChange={setAbout}>
        <SheetContent className="about-sheet glass">
          <div className="eyebrow">来源与许可归属</div>
          <SheetTitle className="structure-title">精密人体三维图谱 Pro</SheetTitle>
          <SheetDescription>基于 BodyParts3D 4.0 与 Terminologia Anatomica 2（Z-Anatomy）深度增强。</SheetDescription>
          <div className="about-copy">
            <p>
              <strong>核心能力升级</strong>
              <br />• 2,234 个独立网格 · 228 万三角面 · 15 大解剖系统
              <br />• 中 / 英 / 拉丁 TA2 权威三语对照与模糊检索（{kb ? `${kb.stats.ta2Matched} 条 TA2 拉丁映射` : '加载中'}）
              <br />• 实时三轴剖切平面、洋葱式逐层剥离与撤销、无穿帮幽灵透视（X-Ray）
              <br />• 肌肉起止点 / 神经支配 / 供血动脉 3D 多色关系联动高亮
            </p>
            <h3>开源数据与署名致谢</h3>
            <p>
              • <strong>BodyParts3D 4.0</strong>，© The Database Center for Life Science (DBCLS)，CC BY-SA 2.1 JP / CC BY 4.0。
              <br />• <strong>Z-Anatomy / TA2.csv</strong>，CC BY-SA 4.0。
              <br />• 基础 Web 架构源自 <strong>ashemag/human-atlas</strong> 与 <strong>lll888666/human-atlas-chinese</strong>（MIT）。
            </p>
          </div>
        </SheetContent>
      </Sheet>
    </main>
  );
}
