/* Current frozen-model evidence only; no axis names inferred in the browser. */
(() => {
  const ROOT = '/atlas/direction-profiles/';
  const VERSION=new URL(document.currentScript.src).searchParams.get('v')||'';
  const esc = value => String(value ?? '').replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
  let request;
  const load = () => request ||= fetch(ROOT+'profiles.json?v='+VERSION).then(r => {
    if (!r.ok) throw new Error('Direction evidence could not be loaded.');
    return r.json();
  });
  const percent = value => value.toLocaleString(undefined,{maximumFractionDigits:1});
  const score = value => Number(value).toPrecision(3);
  const mapURL = (axis, pano) => '/#/atlas?layers=imagery,current-axis&m_axis='+axis+'&e='+pano.east.toFixed(1)+'&n='+pano.north.toFixed(1)+'&width=5&ce='+pano.east.toFixed(1)+'&cn='+pano.north.toFixed(1)+'&cw=5';

  function terms(profile,pole,compact,options={}) {
    const total=profile.caption_counts[pole], records=profile.words[pole];
    const seen=new Set();
    const interior=/(?:carpet|dashboard|windshield|vehicle interior|tunnel interior|ceiling)/i;
    const shown=compact?records.filter(t=>{if(options.screenPreviewWords&&interior.test(t.term))return false;if(seen.has(t.term))return false;seen.add(t.term);return true;}).slice(0,4):records;
    if(compact) return '<div class="dp-words">'+shown.map(t=>'<span title="'+esc(`${t.captions_in_pole.toLocaleString()} of ${total.toLocaleString()} captions on this side; ${t.lift}× overall frequency after equal-capture weighting`)+'">'+esc(t.term)+'</span>').join('')+'</div>';
    return '<div class="dp-table-wrap"><table class="dp-terms"><thead><tr><th>Caption phrase</th><th>Caption language</th><th>Captions on this side</th><th>Frequency relative to all captions</th></tr></thead><tbody>'+shown.map(t=>'<tr><td>'+esc(t.term)+'</td><td>'+esc(t.lang==='missing'?'Unrecorded':t.lang)+'</td><td>'+t.captions_in_pole.toLocaleString()+' / '+total.toLocaleString()+'</td><td>'+t.lift.toFixed(2)+'×</td></tr>').join('')+'</tbody></table></div>';
  }

  function gallery(profile,pole,data,compact,examples) {
    return '<div class="dp-panoramas">'+(examples||profile.panoramas[pole]).map(item=>{
      const pano=data.panoramas[String(item.capture_id)];
      return '<figure class="dp-panorama"><a class="dp-panorama-open" href="'+ROOT+pano.file+'" target="_blank" rel="noopener" title="Open this stitched panorama at full size"><img loading="lazy" src="'+ROOT+pano.file+'" width="1024" height="192" alt="360-degree panorama from capture '+item.capture_id+'; score '+score(item.score)+'"></a><figcaption><span>Score '+score(item.score)+' · sample percentile '+percent(item.sample_percentile)+'</span>'+(compact?'':'<a href="'+mapURL(profile.axis,pano)+'">Locate on map ↗</a><small>Capture '+item.capture_id+' · '+pano.global_indices.length+' original views</small>')+'</figcaption></figure>';
    }).join('')+'</div>';
  }

  function ordinary(profile,pole) {
    const item=profile.original_examples.find(e=>e.band===pole);
    const group=Math.floor((profile.axis-1)/64), slot=((profile.axis-1)%64)*2+(pole==='high'?1:0);
    const style=`background-image:url('/atlas/directions/photos_${String(group).padStart(2,'0')}.webp');background-position:-${(slot%8)*192}px -${Math.floor(slot/8)*170}px`;
    return '<figure class="dp-ordinary"><div class="dp-ordinary-image" role="img" aria-label="Whole-sample '+pole+' score example" style="'+style+'"></div><figcaption>Whole-sample '+(pole==='low'?'2nd':'98th')+' percentile example · score '+score(item.score)+'<small>Capture '+item.capture_id+'; '+item.global_index.length+' admitted view'+(item.global_index.length===1?'':'s')+'</small></figcaption></figure>';
  }

  async function render(axis,element,options={}) {
    // Accept element-first for older integrations while root uses axis-first.
    if(axis instanceof Element) [axis,element]=[element,axis];
    axis=Math.max(1,Math.min(2112,Math.round(Number(axis)||1)));
    if(typeof element==='string') element=document.querySelector(element);
    if(!element) return;
    const token={};element._directionProfileRequest=token;
    const compact=options.compact!==false;
    element.classList.add('direction-profile');
    element.classList.toggle('dp-compact',compact);
    element.innerHTML='<p class="dp-note">Loading photographs and measured words…</p>';
    try {
      const data=await load();if(element._directionProfileRequest!==token)return;
      const profile=data.axes[String(axis)];
      if(!profile)throw new Error('No evidence is available for this direction.');
      const choices=options.examples||null;
      if(choices) for(const pole of ['low','high']) for(const item of choices[pole]) {
        const photo=data.panoramas[String(item.capture_id)];
        if(!photo||photo.image_sha256!==item.image_sha256) throw new Error('Photographic evidence did not match its provenance.');
      }
      const columns=['low','high'].map(pole=>'<section class="dp-pole"><h3>'+(pole==='low'?'Low scores':'High scores')+'</h3>'+(compact?terms(profile,pole,true,options)+gallery(profile,pole,data,true,choices&&choices[pole]):gallery(profile,pole,data,false)+ordinary(profile,pole)+'<h3>Measured caption phrases</h3>'+terms(profile,pole,false))+'</section>').join('');
      const intro=compact?'<p class="dp-note">National examples of this direction. Words are measured caption associations.</p>':'<p class="dp-intro">The two sides show how this visual direction changes across photographed environments. Each strip is a complete turn around one capture, reconstructed from its four original camera views.</p>';
      const link='<a class="dp-profile-link" href="'+ROOT+'?axis='+axis+'" target="_blank" rel="noopener">Explore this direction: panoramas, words and evidence ↗</a>';
      const explanation='<p class="dp-note">Three examples per side from '+(choices?options.eligibleCount:data.meta.panorama_pool)+' eligible panoramas, ordered by measured score. Their percentiles compare with all '+data.meta.display_sample.toLocaleString()+' captures in the display sample.</p>';
      const methods=compact?'':`<section class="dp-method"><h2>What these examples tell us</h2><p>The panorama gallery shows the three lowest and three highest scores among ${data.meta.panorama_pool} complete four-view panoramas already recovered locally. It is an availability-limited illustration: panoramic captures cover fewer image sources than the full collection. The separate whole-sample examples retain the original 2nd and 98th percentile selections.</p><p>The displayed panoramas use the same capture and original image identities as the scores. Four 90° views are reprojected into a continuous 360° strip, retaining a 66° vertical band. Their scores average the admitted parts of the capture's original views. The panorama keeps the original photographic context; it does not imply that excluded image parts entered the score. No nearby photograph or generated pixels are substituted.</p><h2>What the words mean</h2><p>These phrases occur more often in captions of views at the low or high end of this direction. The measurement uses the bottom and top weighted tenth of view scores across ${data.meta.word_evidence.captions.toLocaleString()} captions, with each capture receiving equal total weight. Frequencies are compared with the entire caption population. The table gives unweighted caption counts alongside this weighted frequency ratio, so their ratio need not equal the frequency ratio.</p><p>Phrase records retain their source language labels; repeated phrases with different language labels are not pooled. These are descriptive associations, not validated names. They can include season, capture conditions, place names and caption errors. No language significance claim is made here. National words and photographs stay fixed when the map reorders directions for a local view.</p><details><summary>Data and reproducibility</summary><p>Frozen model: <code>${esc(data.meta.model)}</code></p><p>${esc(data.meta.selection)}</p><p>${esc(data.meta.panorama_method)}</p><a href="${ROOT}profiles.json">Download scores, exact image identities, caption counts and provenance</a></details></section>`;
      element.innerHTML=intro+(compact?link:'')+'<div class="dp-columns">'+columns+'</div>'+explanation+(compact?'':methods);
    } catch(error) { if(element._directionProfileRequest===token)element.innerHTML='<p class="dp-note">'+esc(error.message)+'</p>'; }
  }
  window.DirectionProfiles={render,load};
})();
