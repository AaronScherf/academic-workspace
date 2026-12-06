const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const vm = require("node:vm");
const nodePath = require("node:path");
const {createHash,webcrypto} = require("node:crypto");

const path = process.env.APPLY_EXPLANATIONS_SCRIPT;
if (!path || !fs.existsSync(path))
  throw new Error("Set APPLY_EXPLANATIONS_SCRIPT to the nested-vault Apply Explanations.md");
const context = {__APPLY_EXPLANATIONS_TEST__: true,crypto:webcrypto,TextEncoder,setInterval,clearInterval,Date};
vm.runInNewContext(fs.readFileSync(path, "utf8"), context, {filename:path});
const ax = context.__APPLY_EXPLANATIONS_EXPORTS__;

const fixDir = nodePath.join(__dirname,"fixtures","framed_explainer");
const load = (name) => JSON.parse(fs.readFileSync(nodePath.join(fixDir,name),"utf8"));
const elements = () => load("scene_elements_ok.json");
const J = (x) => JSON.stringify(x);
const sectionFrame = {x:5960,y:60,width:100,height:100};
const framesOf = (els,extra=[sectionFrame]) =>
  els.filter(e=>e.type==="frame").concat(extra);

test("ok fixture validates", () => {
  const r=ax.validateResult(load("result_ok.json"),elements());
  assert.equal(J(r.errors),"[]");
  assert.equal(r.ok,true);
});

test("duplicate stroke fails and names the id", () => {
  const r=ax.validateResult(load("result_dup_stroke.json"),elements());
  assert.equal(r.ok,false);
  assert.ok(r.errors.some(e=>e.includes("duplicate stroke k1")));
});

test("unknown slide, three paragraphs and reserved text fail", () => {
  const bad=load("result_ok.json");
  bad.slides[0].slide_id="nope";
  assert.ok(ax.validateResult(bad,elements()).errors.some(e=>e.includes("unknown slide nope")));
  const three=load("result_ok.json");
  three.slides[0].card.paragraphs.push("third");
  assert.ok(ax.validateResult(three,elements()).errors.some(e=>e.includes("exactly two")));
  const marker=load("result_ok.json");
  marker.sections[0].transcription="x # Markdown Images y";
  assert.ok(ax.validateResult(marker,elements()).errors.some(e=>e.includes("reserved")));
});

test("resolved fixture passes coverage with its section frame; counts match", () => {
  const els=elements();
  const a=ax.auditCoverage(load("result_resolved_ok.json"),els,framesOf(els));
  assert.equal(a.ok,true);
  assert.equal(J(a.counts),J({assigned:2,fallback_nearest:1,section:1}));
});

test("stroke outside every frame fails outsideFrame", () => {
  const els=elements();
  const a=ax.auditCoverage(load("result_resolved_ok.json"),els,framesOf(els,[]));
  assert.equal(a.ok,false);
  assert.equal(J(a.outsideFrame),J(["k4"]));
});

test("stroke missing from every disposition fails coverage", () => {
  const els=elements(), res=load("result_resolved_ok.json");
  res.slides[0].ink[0].stroke_ids=["k1"];   // k2 dropped
  const a=ax.auditCoverage(res,els,framesOf(els));
  assert.equal(a.ok,false);
  assert.equal(J(a.missing),J(["k2"]));
});

test("duplicated stroke fails coverage", () => {
  const els=elements(), res=load("result_resolved_ok.json");
  res.sections[0].stroke_ids=["k4","k1"];
  const a=ax.auditCoverage(res,els,framesOf(els));
  assert.equal(a.ok,false);
  assert.equal(J(a.duplicated),J(["k1"]));
});

test("deleted strokes are ignored by the audit", () => {
  const els=elements();
  els.push({id:"kd",type:"freedraw",x:99999,y:99999,width:5,height:5,isDeleted:true});
  const a=ax.auditCoverage(load("result_resolved_ok.json"),els,framesOf(els));
  assert.equal(a.ok,true);
});

const slide907 = {x:0,y:0,width:907,height:510};
const frameAt = (x,w=3300,h=600) => ({x,y:-10,width:w,height:h});
const natural = {w:1000,h:547};
const plain = (v) => JSON.parse(JSON.stringify(v));
const near = (a,b,eps=0.01) => Math.abs(a-b) < eps;

test("slot is left of the slide, top-aligned, 4 percent gap, 1.08x width (LIML2 convention)", () => {
  const r=ax.planCardSlot(frameAt(-1100),slide907,natural,[]);
  assert.equal(r.ok,true);
  assert.ok(near(r.w,1.08*907));
  assert.ok(near(r.x+r.w,-0.04*907));
  assert.equal(r.y,0);
  assert.ok(near(r.h,547*r.w/1000));
});

test("width is clamped to the free frame width when expansion is not offered", () => {
  const r=ax.planCardSlot(frameAt(-600),slide907,natural,[]);
  assert.equal(r.ok,true);
  assert.ok(near(r.x,-600));
  assert.ok(r.w < 1.08*907 && r.w >= 0.5*907);
});

test("ink in the slot yields placement_conflict", () => {
  const r=ax.planCardSlot(frameAt(-1100),slide907,natural,[{x:-500,y:100,width:50,height:50}]);
  assert.equal(r.ok,false);
  assert.equal(r.reason,"placement_conflict");
});

test("expansion happens only when allowed by the caller", () => {
  const narrow=frameAt(-200);
  const denied=ax.planCardSlot(narrow,slide907,natural,[],{canExpand:()=>false});
  assert.equal(denied.ok,false);
  const allowed=ax.planCardSlot(narrow,slide907,natural,[],{canExpand:()=>true});
  assert.equal(allowed.ok,true);
  assert.ok(near(allowed.w,1.08*907));
  assert.ok(allowed.expandFrame.x <= allowed.x);
  assert.ok(allowed.expandFrame.x+allowed.expandFrame.width >= narrow.x+narrow.width);
});

test("expansion is preferred over clamping when allowed", () => {
  const r=ax.planCardSlot(frameAt(-600),slide907,natural,[],{canExpand:()=>true});
  assert.ok(near(r.w,1.08*907));
  assert.ok(r.expandFrame);
});

test("slot scales with slide size (607 and 1473 wide)", () => {
  const small={x:0,y:0,width:607,height:457}, big={x:0,y:0,width:1473,height:828};
  const a=ax.planCardSlot(frameAt(-800,2600,560),small,natural,[]);
  const b=ax.planCardSlot(frameAt(-2000,6000,900),big,natural,[]);
  assert.ok(near(a.w,1.08*607) && near(a.x+a.w,-0.04*607));
  assert.ok(near(b.w,1.08*1473) && near(b.x+b.w,-0.04*1473));
});

test("card taller than the frame is a conflict unless expansion is allowed", () => {
  const short=frameAt(-1100,3300,400);
  assert.equal(ax.planCardSlot(short,slide907,natural,[]).ok,false);
  assert.equal(ax.planCardSlot(short,slide907,natural,[],{canExpand:()=>true}).ok,true);
});

test("card action: create, noop, update_stale, skipped_existing", () => {
  const cards=new Map([["k1",{fingerprint:"fpA"}]]);
  assert.equal(ax.decideCardAction(cards,"k2","fpA",false),"create");
  assert.equal(ax.decideCardAction(cards,"k1","fpA",false),"noop");
  assert.equal(ax.decideCardAction(cards,"k1","fpB",false),"update_stale");
  assert.equal(ax.decideCardAction(cards,"k2","fpA",true),"skipped_existing");
  assert.equal(ax.decideCardAction(cards,"k1","fpB",true),"update_stale");
});

test("refWidth sizes the card from a reference width instead of the box width", () => {
  const inkBox={x:0,y:0,width:300,height:200};
  const r=ax.planCardSlot(frameAt(-1500),inkBox,natural,[],{refWidth:907});
  assert.ok(near(r.w,1.08*907));
  assert.ok(near(r.x+r.w,-0.04*907));
});

// ---- applyResolved orchestration (adapter stubbed; real card creation is a live probe) ----
function makeAdapter(els, o={}) {
  const calls=[]; let n=0;
  return {calls,
    measureCard: async () => ({w:1000,h:547}),
    createCard: async (spec) => {
      calls.push(["create",spec.key]);
      const id="card"+(++n);
      if (!o.dropCard) els.push({id,type:"image",x:spec.x,y:spec.y,width:spec.w,height:spec.h,
        fileId:"f"+id,frameId:spec.frameId,
        customData:{markdownImage:{schemaVersion:1},autoExplainKey:spec.key,
          autoExplainFingerprint:spec.fingerprint,autoExplainText:spec.textHash}});
      return {id};
    },
    deleteElement: async (id) => { calls.push(["delete",id]);
      els.find(e=>e.id===id).isDeleted=true; },
    expandFrame: async (id,b) => { calls.push(["expand",id]);
      Object.assign(els.find(e=>e.id===id),b); },
    writeSections: async (json) => { calls.push(["sections",json.sections.length]); this_last=json; },
    getElements: () => els};
}
let this_last=null;
const ctxFor = (els, adapter, resolved=load("result_resolved_ok.json"), sha="1".repeat(40)) =>
  ({resolved, elements:els, sceneSha1:sha, adapter});

test("apply aborts with no write when the scene hash differs from collect", async () => {
  const els=elements(), ad=makeAdapter(els);
  els.find(e=>e.id==="k1").x+=500;   // handwriting really moved
  await assert.rejects(ax.applyResolved(ctxFor(els,ad,undefined,"2".repeat(40))),
    /changed since collect/);
  assert.equal(ad.calls.length,0);
});

test("apply refuses when the coverage audit fails", async () => {
  const els=elements(), ad=makeAdapter(els), res=load("result_resolved_ok.json");
  res.slides[0].ink[0].stroke_ids=["k1"];   // k2 has no disposition
  await assert.rejects(ax.applyResolved(ctxFor(els,ad,res)),/coverage/);
  assert.equal(ad.calls.length,0);
});

test("a follow-up apply survives the framer rewriting the file when the strokes are unchanged", async () => {
  const els=elements(), ad=makeAdapter(els);
  const out=await ax.applyResolved(ctxFor(els,ad,undefined,"2".repeat(40)));
  assert.equal(out.find(r=>r.key==="t--x|f1|s1").action,"create");
});

test("a failed card creation leaves the old card in place", async () => {
  const els=elements(), ad=makeAdapter(els);
  await ax.applyResolved(ctxFor(els,ad));
  const res=load("result_resolved_ok.json"); res.fingerprints.s1="fpNEW";
  ad.createCard=async()=>{ throw new Error("adapter down"); };
  await assert.rejects(ax.applyResolved(ctxFor(els,ad,res)),/adapter down/);
  assert.equal(els.filter(e=>!e.isDeleted && e.customData?.autoExplainKey==="t--x|f1|s1").length,1);
});

test("sections.json is written last, after the cards exist", async () => {
  const els=elements(), ad=makeAdapter(els);
  await ax.applyResolved(ctxFor(els,ad));
  assert.equal(ad.calls[ad.calls.length-1][0],"sections");
});

test("apply refuses a result with no namespace instead of crashing", async () => {
  const els=elements(), ad=makeAdapter(els), res=load("result_resolved_ok.json");
  delete res.namespace;
  await assert.rejects(ax.applyResolved(ctxFor(els,ad,res)),/namespace/);
});

test("apply writes cards, creates one card for s1, reports the rest", async () => {
  const els=elements(), ad=makeAdapter(els);
  const results=await ax.applyResolved(ctxFor(els,ad));
  assert.ok(ad.calls.some(c=>c[0]==="expand" && c[1]==="f1"));
  const byKey=Object.fromEntries(results.map(r=>[r.key,r.action]));
  assert.equal(byKey["t--x|f1|s1"],"create");
  assert.equal(byKey["t--x|f2|s2"],"needs_review");
  assert.equal(Object.values(byKey).filter(a=>a==="awaiting_frame").length,1);
  assert.equal(this_last.sections[0].kind,"standalone");
  const card=els.find(e=>e.customData?.autoExplainKey==="t--x|f1|s1");
  const f1=els.find(e=>e.id==="f1");
  assert.ok(card.x+card.width <= -0.04*907+0.01 && card.x >= f1.x);
});

test("rerun on unchanged input is a no-op", async () => {
  const els=elements(), ad=makeAdapter(els);
  await ax.applyResolved(ctxFor(els,ad));
  const before=ad.calls.filter(c=>c[0]==="create").length;
  const again=await ax.applyResolved(ctxFor(els,ad));
  assert.equal(ad.calls.filter(c=>c[0]==="create").length,before);
  assert.equal(again.find(r=>r.key==="t--x|f1|s1").action,"noop");
});

test("changed fingerprint replaces the card once, never duplicates it", async () => {
  const els=elements(), ad=makeAdapter(els);
  await ax.applyResolved(ctxFor(els,ad));
  const res=load("result_resolved_ok.json"); res.fingerprints.s1="fpNEW";
  const out=await ax.applyResolved(ctxFor(els,ad,res));
  assert.equal(out.find(r=>r.key==="t--x|f1|s1").action,"update_stale");
  const live=els.filter(e=>!e.isDeleted && e.customData?.autoExplainKey==="t--x|f1|s1");
  assert.equal(live.length,1);
  assert.equal(live[0].customData.autoExplainFingerprint,"fpNEW");
});

test("a manual explanation in the frame is protected", async () => {
  const els=elements(), ad=makeAdapter(els);
  els.push({id:"manual",type:"image",x:-1000,y:0,width:950,height:500,fileId:"m",
    frameId:"f1",customData:{markdownImage:{schemaVersion:1}}});
  const out=await ax.applyResolved(ctxFor(els,ad));
  assert.equal(out.find(r=>r.key==="t--x|f1|s1").action,"skipped_existing");
  assert.equal(ad.calls.filter(c=>c[0]==="create").length,0);
});

test("a blocked slot is a placement_conflict and leaves the frame untouched", async () => {
  const els=elements(), ad=makeAdapter(els);
  els.push({id:"blocker",type:"image",x:-500,y:100,width:200,height:200,fileId:"b"});
  const out=await ax.applyResolved(ctxFor(els,ad));
  assert.equal(out.find(r=>r.key==="t--x|f1|s1").action,"placement_conflict");
  assert.equal(ad.calls.filter(c=>c[0]==="create"||c[0]==="expand").length,0);
});

test("post-save audit failure aborts loudly", async () => {
  const els=elements(), ad=makeAdapter(els,{dropCard:true});
  await assert.rejects(ax.applyResolved(ctxFor(els,ad)),/Post-save audit/);
});

// ---- cards placed in the slot Lay Out Pages planned ----
const slotFrame = (slot, extra={}) => ({id:"F",type:"frame",x:100,y:200,width:1200,height:900,
  customData: slot ? {layoutSlot: slot} : {layoutSlotNone: true}, ...extra});

test("slot card fits the slot width, top-aligned at the slot corner", () => {
  const r=ax.planSlotCard(slotFrame({dx:20,dy:30,w:400,h:800}),{w:1000,h:547});
  assert.equal(r.ok,true);
  assert.ok(near(r.x,120)&&near(r.y,230)&&near(r.w,400)&&near(r.h,547*0.4));
  assert.equal(r.limited,false);
});

test("a card taller than the slot is scaled down to the slot height and flagged", () => {
  const r=ax.planSlotCard(slotFrame({dx:0,dy:0,w:400,h:200}),{w:1000,h:547});
  assert.equal(r.ok,true); assert.ok(near(r.h,200)); assert.ok(r.w<400); assert.equal(r.limited,true);
});

test("a frame marked layoutSlotNone refuses a card with reason no_slot", () => {
  const r=ax.planSlotCard(slotFrame(null),{w:1000,h:547});
  assert.equal(r.ok,false); assert.equal(r.reason,"no_slot");
});

test("apply places the card in the frame's layout slot, with no frame expansion", async () => {
  const els=elements(), ad=makeAdapter(els);
  const f1=els.find(e=>e.id==="f1");
  f1.customData={...(f1.customData||{}),layoutSlot:{dx:10,dy:20,w:300,h:700}};
  await ax.applyResolved(ctxFor(els,ad));
  const card=els.find(e=>e.customData?.autoExplainKey==="t--x|f1|s1");
  assert.ok(near(card.x,f1.x+10)&&near(card.y,f1.y+20)&&near(card.width,300));
  assert.ok(!ad.calls.some(c=>c[0]==="expand"));
});

test("a frame with no slot reports placement_conflict (no_slot) and leaves the scene alone", async () => {
  const els=elements(), ad=makeAdapter(els);
  const f1=els.find(e=>e.id==="f1");
  f1.customData={...(f1.customData||{}),layoutSlotNone:true};
  const results=await ax.applyResolved(ctxFor(els,ad));
  const r=results.find(x=>x.key==="t--x|f1|s1");
  assert.equal(r.action,"placement_conflict"); assert.equal(r.reason,"no_slot");
  assert.ok(!ad.calls.some(c=>c[0]==="create"));
});

// ---- finding the resolved file without asking for a path ----
const fakeFs = (tree) => ({
  readdirSync: (d) => Object.keys(tree).filter(k=>k.startsWith(d+"/")).map(k=>k.slice(d.length+1).split("/")[0])
    .filter((v,i,a)=>a.indexOf(v)===i),
  existsSync: (p) => p in tree || Object.keys(tree).some(k=>k.startsWith(p+"/")),
  statSync: (p) => ({mtimeMs: tree[p]})
});

test("findResolved picks the newest resolved file of this scene across run folders", () => {
  const hub="/h", scene="Micro scratch 2026.excalidraw.md";
  const tree={
    "/h/.agent_work/20261115-1/Micro_scratch_2026.excalidraw--aaa/result.resolved.json": 100,
    "/h/.agent_work/20261116-2/Micro_scratch_2026.excalidraw--bbb/result.resolved.json": 300,
    "/h/.agent_work/20261116-2/Other_scene.excalidraw--ccc/result.resolved.json": 900,
    "/h/.agent_work/20261117-3/Micro_scratch_2026.excalidraw--ddd/result.json": 500};
  const r=ax.findResolved(fakeFs(tree),hub,scene);
  assert.equal(r.path,"/h/.agent_work/20261116-2/Micro_scratch_2026.excalidraw--bbb/result.resolved.json");
  assert.equal(r.candidates,2);
});

test("findResolved returns null when this scene has no resolved file", () => {
  assert.equal(ax.findResolved(fakeFs({}),"/h","x.excalidraw.md"),null);
});

// ---- continuation cards: a card for a page-2 frame, keyed by parent slide + part, so a re-layout finds them ----
const withContinuation = (card) => {
  const els = elements();
  els.push({id:"fc",type:"frame",x:5000,y:0,width:1200,height:900,name:"003 Slide 3 (2)",
    customData:{splitOf:"f1",part:2,layoutSlot:{dx:30,dy:40,w:350,h:700}}});
  const resolved = load("result_resolved_ok.json");
  resolved.fingerprints["cont:fc"] = "fpc";
  resolved.continuations = [{frame_id:"fc",parent_slide_id:"s1",stroke_ids:[],transcription:"x",
    legibility:"legible",card}];
  return {els, resolved};
};
const OK_CARD = {status:"ok",reason:null,paragraphs:["Second page of the derivation.","It extends the first stage."]};

test("a continuation card is placed in its frame's slot, keyed by its slide and part", async () => {
  const {els, resolved} = withContinuation(OK_CARD), ad = makeAdapter(els);
  const results = await ax.applyResolved(ctxFor(els, ad, resolved));
  const r = results.find(x => x.key === "t--x|fc|cont:s1:2");
  assert.equal(r.action, "create");
  const card = els.find(e => e.customData?.autoExplainKey === "t--x|fc|cont:s1:2");
  assert.ok(near(card.x, 5030) && near(card.y, 40) && near(card.width, 350));
  assert.equal(card.customData.autoExplainFingerprint, "fpc");
});

test("a continuation card needing review is reported, not placed", async () => {
  const {els, resolved} = withContinuation({status:"needs_review",reason:"too dense",paragraphs:[]});
  const results = await ax.applyResolved(ctxFor(els, makeAdapter(els), resolved));
  assert.equal(results.find(x => x.key === "t--x|fc|cont:s1:2").action, "needs_review");
});

test("a continuation whose frame is gone is reported as no_frame", async () => {
  const {els, resolved} = withContinuation(OK_CARD);
  resolved.continuations[0].frame_id = "gone";
  const results = await ax.applyResolved(ctxFor(els, makeAdapter(els), resolved));
  const r = results.find(x => x.key === "t--x|gone|cont:s1:2");
  assert.equal(r.action, "needs_review"); assert.equal(r.reason, "no_frame");
});

test("rerunning with the same continuation card is a no-op", async () => {
  const {els, resolved} = withContinuation(OK_CARD), ad = makeAdapter(els);
  await ax.applyResolved(ctxFor(els, ad, resolved));
  const again = await ax.applyResolved(ctxFor(els, makeAdapter(els), resolved));
  assert.equal(again.find(x => x.key === "t--x|fc|cont:s1:2").action, "noop");
});

test("reserved text in a continuation card fails validation", () => {
  const {els, resolved} = withContinuation({...OK_CARD, paragraphs:["## Agent output", "b"]});
  assert.equal(ax.validateResult(resolved, els).ok, false);
});

// ---- a second click while Apply is still running must not start a second run ----
test("a second run started while the first is busy is refused, and the lock is released after", async () => {
  const store = {}; let release; const gate = new Promise(r => release = r);
  const first = ax.runExclusive(async () => { await gate; return "done"; }, store, 1000);
  const second = await ax.runExclusive(async () => "should not run", store, 1000);
  assert.equal(second.busy, true);
  release();
  assert.deepEqual(plain(await first), {busy:false, value:"done"});
  assert.equal((await ax.runExclusive(async () => "again", store, 1001)).value, "again");
});

test("an error releases the lock, and a stale lock from a crashed run expires", async () => {
  const store = {};
  await assert.rejects(ax.runExclusive(async () => { throw new Error("boom"); }, store, 0));
  assert.equal((await ax.runExclusive(async () => "ok", store, 1)).busy, false);
  store.applyExplanationsBusySince = 100;                    // a lock left behind
  assert.equal((await ax.runExclusive(async () => "ok", store, 100 + 11 * 60 * 1000)).busy, false);
  assert.equal((await ax.runExclusive(async () => "x", {applyExplanationsBusySince: 100}, 100 + 1000)).busy, true);
});

test("after a re-layout gave the page a new frame id, the continuation card is updated, not duplicated", async () => {
  const {els, resolved} = withContinuation(OK_CARD);
  await ax.applyResolved(ctxFor(els, makeAdapter(els), resolved));
  const fr = els.find(e => e.id === "fc"); fr.id = "fc2";                      // layout recreated the frame
  resolved.continuations[0].frame_id = "fc2"; resolved.fingerprints["cont:fc2"] = "fpc2";
  const ad = makeAdapter(els);
  const again = await ax.applyResolved(ctxFor(els, ad, resolved));
  assert.equal(again.find(x => x.key === "t--x|fc2|cont:s1:2").action, "update_stale");
  const cards = els.filter(e => !e.isDeleted && e.customData?.autoExplainKey?.endsWith("|cont:s1:2"));
  assert.equal(cards.length, 1);
});

test("after a re-layout gave the slide a new frame id, the slide's card is updated, not duplicated", async () => {
  const els = elements(), resolved = load("result_resolved_ok.json");
  await ax.applyResolved(ctxFor(els, makeAdapter(els), resolved));
  const n0 = els.filter(e => !e.isDeleted && e.customData?.autoExplainKey).length;
  const oldId = resolved.slides[0].frame_id, newId = oldId + "x";
  els.find(e => e.id === oldId).id = newId;
  resolved.slides[0].frame_id = newId;
  resolved.fingerprints[resolved.slides[0].slide_id] += "-moved";
  const again = await ax.applyResolved(ctxFor(els, makeAdapter(els), resolved));
  assert.ok(again.some(x => x.action === "update_stale"));
  assert.equal(els.filter(e => !e.isDeleted && e.customData?.autoExplainKey).length, n0);
});

// ---- cards rendered at the width their slot needs ----
// text of constant area A: layout height = A / W, so aspect(W) = A / W^2
const areaAspect = (A) => async (W) => A / (W * W);
const slotFx = {w: 1568, h: 254}, PAGE = 1629;     // a wide, short slot on a 1629 px page (ppt = 2.057 canvas px per pt)

const S1 = 1;                                        // print scale: 1 canvas px = 1 printed pt
const slotS = {w: 700, h: 120};
test("fitCardFixedFont: short text prints at the card size and the box shrinks to the text", async () => {
  const fit = await ax.fitCardFixedFont(areaAspect(60000), slotS, S1);
  assert.ok(near(fit.fontPt, 10.5, 0.01), "font " + fit.fontPt);
  assert.ok(fit.h < slotS.h - 1, "box is as tall as the text, not the slot: " + fit.h);
  assert.ok(near(fit.w, slotS.w, 1e-6));
  assert.equal(fit.small, false);
});

test("fitCardFixedFont: text a little too long for the slot steps the font down to fit, not below 10 pt", async () => {
  const fit = await ax.fitCardFixedFont(areaAspect(206760), slotS, S1);     // needs about 10.2 pt in this slot
  assert.ok(fit.fontPt > 10 && fit.fontPt < 10.5, "font " + fit.fontPt);
  assert.ok(fit.h <= slotS.h + 1e-6);
  assert.equal(fit.small, false);
});

test("fitCardFixedFont: text too long even at 10 pt is flagged small with its true font, never clipped", async () => {
  const fit = await ax.fitCardFixedFont(areaAspect(600000), slotS, S1);
  assert.equal(fit.small, true);
  assert.ok(fit.fontPt < 10, "true printed font " + fit.fontPt);
  assert.ok(near(fit.h, slotS.h, 1e-6));
  assert.ok(fit.w <= slotS.w + 1e-6);
});

test("fitCardFixedFont: the font in canvas px is pt / s, whatever the page scale", async () => {
  for (const s of [0.5, 1, 1.4]) {
    const fit = await ax.fitCardFixedFont(areaAspect(60000), {w: 700 / s, h: 120 / s}, s);
    assert.ok(near(fit.fontPt, 10.5, 0.01), "font " + fit.fontPt);
    assert.ok(near(fit.renderWidth, 16 * (700 / s) * s / 10.5, 1));
  }
});

test("fitCardFixedFont needs at most 4 renders", async () => {
  for (const A of [60000, 206760, 600000]) {
    let n = 0;
    await ax.fitCardFixedFont(async (W) => { n++; return A / (W * W); }, slotS, S1);
    assert.ok(n <= 4, "renders " + n + " for area " + A);
  }
});

test("decideCardAction re-renders a card whose slot changed or that was never rendered for one", () => {
  const ex = new Map([["k", {id: "c", fingerprint: "fp", slot: "10x10@100"}]]);
  assert.equal(ax.decideCardAction(ex, "k", "fp", false, "10x10@100"), "noop");
  assert.equal(ax.decideCardAction(ex, "k", "fp", false, "20x10@100"), "update_stale");
  const old = new Map([["k", {id: "c", fingerprint: "fp"}]]);                       // made before slot rendering existed
  assert.equal(ax.decideCardAction(old, "k", "fp", false, "10x10@100"), "update_stale");
  assert.equal(ax.decideCardAction(old, "k", "fp", false, null), "noop");           // no slot to render for
});

const slotted = () => {
  const els = elements();
  const f = els.find(e => e.id === "f1");
  f.width = 1629; f.height = 1259;
  f.customData = {layoutSlot: {dx: 30, dy: 1000, w: 1568, h: 254}};
  return els;
};
const fitAdapter = (els, A = 100000) => {
  const ad = makeAdapter(els); ad.fits = [];
  ad.fitCard = async (markdown, slot, s) => { const fit = await ax.fitCardFixedFont(areaAspect(A), slot, s); ad.fits.push(fit); return fit; };
  const create = ad.createCard;
  ad.createCard = async (spec) => { ad.lastSpec = spec; return create(spec); };
  return ad;
};

test("a slotted card is rendered at the fitted width, sized to the fit and placed in the slot", async () => {
  const els = slotted(), ad = fitAdapter(els);
  await ax.applyResolved(ctxFor(els, ad));
  const spec = ad.lastSpec, fit = ad.fits[0];
  assert.equal(spec.renderWidth, fit.renderWidth);
  assert.ok(Math.abs(spec.w - fit.w) < 1e-6 && Math.abs(spec.h - fit.h) < 1e-6);
  const fr = els.find(e => e.id === "f1");
  assert.ok(Math.abs(spec.x - (fr.x + 30)) < 1e-6 && Math.abs(spec.y - (fr.y + 1000)) < 1e-6, "top-left of the slot");
  assert.ok(spec.w <= 1568 + 1e-6 && spec.h <= 254 + 1e-6);
  assert.equal(spec.slotKey, "1568x254@1629");
});

test("re-running Apply with the same slot renders nothing; a changed slot re-renders once", async () => {
  const els = slotted(), ad = fitAdapter(els);
  await ax.applyResolved(ctxFor(els, ad));
  els.filter(e => e.customData?.autoExplainKey).forEach(e => { e.customData.autoExplainSlot = "1568x254@1629"; });
  const nCards = els.filter(e => !e.isDeleted && e.customData?.autoExplainKey).length;
  const again = await ax.applyResolved(ctxFor(els, fitAdapter(els)));
  assert.ok(again.every(r => r.action !== "create" && r.action !== "update_stale"));
  els.find(e => e.id === "f1").customData.layoutSlot.h = 400;                       // layout changed the slot
  const third = await ax.applyResolved(ctxFor(els, fitAdapter(els)));
  assert.ok(third.some(r => r.action === "update_stale"));
  assert.equal(els.filter(e => !e.isDeleted && e.customData?.autoExplainKey).length, nCards, "re-render replaces, never duplicates");
});

test("a text-too-long card is still placed but reported", async () => {
  const els = slotted(), ad = fitAdapter(els, 400000);
  const results = await ax.applyResolved(ctxFor(els, ad));
  assert.ok(results.some(r => r.smallText === true), JSON.stringify(results));
});

// ---- a copied or renamed drawing has another namespace; its old cards must still be recognised ----
const liveCards = (els) => els.filter(e => !e.isDeleted && e.customData?.autoExplainKey);

test("cards written under another namespace (a renamed copy of the drawing) are updated, not duplicated", async () => {
  const els = elements(), resolved = load("result_resolved_ok.json");
  await ax.applyResolved(ctxFor(els, makeAdapter(els), resolved));
  const n0 = liveCards(els).length;
  for (const c of liveCards(els)) c.customData.autoExplainKey = "old-copy" + c.customData.autoExplainKey.slice(c.customData.autoExplainKey.indexOf("|"));
  const again = await ax.applyResolved(ctxFor(els, makeAdapter(els), resolved));
  assert.ok(again.every(r => r.action !== "create"), JSON.stringify(plain(again.map(r => r.action))));
  assert.equal(liveCards(els).length, n0);
});

test("duplicate cards for one slide are cleaned up, keeping the one that matches the result", async () => {
  const els = elements(), resolved = load("result_resolved_ok.json");
  await ax.applyResolved(ctxFor(els, makeAdapter(els), resolved));
  const n0 = liveCards(els).length;
  const orig = liveCards(els)[0], k = orig.customData.autoExplainKey;
  els.push({...JSON.parse(JSON.stringify(orig)), id: "dupe1",
    customData: {...orig.customData, autoExplainKey: "old-ns" + k.slice(k.indexOf("|")), autoExplainFingerprint: "stale"}});
  assert.equal(liveCards(els).length, n0 + 1);
  await ax.applyResolved(ctxFor(els, makeAdapter(els), resolved));
  assert.equal(liveCards(els).length, n0);
  assert.ok(!liveCards(els).some(e => e.id === "dupe1"), "the stale duplicate is the one removed");
});

test("a card whose text changed (same inputs) is re-rendered; one stored without a text hash is refreshed once", async () => {
  const ex = new Map([["k", {id: "c", fingerprint: "fp", slot: null, text: "h1"}]]);
  assert.equal(ax.decideCardAction(ex, "k", "fp", false, null, "h1"), "noop");
  assert.equal(ax.decideCardAction(ex, "k", "fp", false, null, "h2"), "update_stale");
  const old = new Map([["k", {id: "c", fingerprint: "fp", slot: null}]]);
  assert.equal(ax.decideCardAction(old, "k", "fp", false, null, "h2"), "update_stale");
  assert.equal(ax.decideCardAction(old, "k", "fp", false, null), "noop");        // no text given: unchanged behaviour
});

test("rerunning Apply after the card text was repaired re-renders the card, then settles", async () => {
  const els = elements(), resolved = load("result_resolved_ok.json");
  await ax.applyResolved(ctxFor(els, makeAdapter(els), resolved));
  const same = await ax.applyResolved(ctxFor(els, makeAdapter(els), resolved));
  assert.ok(same.every(r => r.action !== "update_stale"));
  resolved.slides[0].card.paragraphs[0] += " Repaired $\frac{a}{b}$.";
  const changed = await ax.applyResolved(ctxFor(els, makeAdapter(els), resolved));
  assert.ok(changed.some(r => r.action === "update_stale"));
  assert.equal(liveCards(els).length, 1);
});

test("with an old card (no text hash) and a new one for the same slide, the new one is kept and nothing is re-rendered", async () => {
  const els = elements(), resolved = load("result_resolved_ok.json");
  await ax.applyResolved(ctxFor(els, makeAdapter(els), resolved));
  const newCard = liveCards(els)[0];
  const oldCard = {...JSON.parse(JSON.stringify(newCard)), id: "oldcard"};
  delete oldCard.customData.autoExplainText;
  els.unshift(oldCard);                                  // the old card comes first in element order
  const ad = makeAdapter(els);
  const results = await ax.applyResolved(ctxFor(els, ad, resolved));
  assert.ok(results.every(r => r.action !== "create" && r.action !== "update_stale"), JSON.stringify(plain(results.map(r => r.action))));
  assert.equal(ad.calls.filter(c => c[0] === "create").length, 0);
  assert.deepEqual(liveCards(els).map(e => e.id), [newCard.id]);
});

test("a long run keeps its lock fresh, so a second click never starts a concurrent run", async () => {
  const store = {};
  let release; const gate = new Promise(r => release = r);
  const realNow = Date.now; let t = 1e12;
  Date.now = () => t;
  try {
    const first = ax.runExclusive(async () => { await gate; return "done"; }, store, t, {heartbeatMs: 5});
    await new Promise(r => setTimeout(r, 30));
    t += 60 * 60 * 1000;                                 // an hour of fake time passes mid-run
    await new Promise(r => setTimeout(r, 30));           // the heartbeat refreshes the lock to the new time
    const second = await ax.runExclusive(async () => "should not run", store, t + 1000);
    assert.equal(second.busy, true);
    release(); await first;
    assert.equal(store.applyExplanationsBusySince, undefined);
  } finally { Date.now = realNow; }
});

test("Apply reports progress while it measures and places cards, and records per-card timings", async () => {
  const els = elements(), resolved = load("result_resolved_ok.json"), seen = [];
  const results = await ax.applyResolved({...ctxFor(els, makeAdapter(els), resolved),
    onProgress: (p) => seen.push(plain(p))});
  assert.ok(seen.length >= 2, "progress events: " + seen.length);
  assert.ok(seen.every(p => ["fit", "place"].includes(p.stage) && p.done >= 1 && p.done <= p.total), JSON.stringify(seen));
  assert.equal(seen[seen.length - 1].stage, "place");
  const placed = results.filter(r => r.cardId);
  assert.ok(placed.length >= 1 && placed.every(r => typeof r.fitMs === "number" && typeof r.createMs === "number"));
});
