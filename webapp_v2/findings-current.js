(() => {
  const comparison=document.querySelector('[data-leading-map-toggle]');
  if(comparison){
    const card=comparison.closest('.leading-map'),link=card.querySelector('.leading-map-image');
    const image=link.querySelector('img'),heading=card.querySelector('.leading-map-direction');
    const share=card.querySelector('.leading-map-share'),photos=card.querySelector('.leading-map-photos');
    const original={src:image.src,href:link.href,alt:image.alt,heading:heading.textContent,
      share:share.textContent,photoHref:photos.href,photoText:photos.textContent};
    comparison.addEventListener('click',()=>{
      const other=comparison.getAttribute('aria-pressed')!=='true';
      comparison.setAttribute('aria-pressed',String(other));
      image.src=other?comparison.dataset.comparisonSrc:original.src;
      link.href=other?comparison.dataset.comparisonHref:original.href;
      image.alt=other?'Observed Direction 1 scores at the same Zürich 5 km photographed locations':original.alt;
      link.setAttribute('aria-label',other?'Open Zürich 5 km Direction 1 comparison map at full size':'Open Zürich 5 km Direction 4 map at full size');
      heading.textContent=other?'Direction 1 here':original.heading;
      share.textContent=other?comparison.dataset.comparisonShare+'% of the variation here':original.share;
      photos.href=other?'/atlas/direction-profiles/?axis=1':original.photoHref;
      photos.textContent=other?'See photographs for Direction 1 ↗':original.photoText;
      comparison.textContent=other?'Return to 5 km leader · Direction 4':'Show Direction 1 in this same 5 km view';
    });
  }
  const panel=document.getElementById('findings-direction-evidence');
  const buttons=Array.from(document.querySelectorAll('[data-direction]'));
  if(!panel||!window.DirectionProfiles)return;
  const version=new URL(document.currentScript.src).searchParams.get('v')||'';
  const examples=fetch('/discoveries/photo_examples.json?v='+version).then(response=>{
    if(!response.ok)throw new Error('Photographic selection could not be loaded.');
    return response.json();
  });
  async function choose(axis){
    buttons.forEach(button=>{const active=Number(button.dataset.direction)===axis;button.classList.toggle('active',active);button.setAttribute('aria-pressed',String(active));});
    try {
      const selection=await examples;
      DirectionProfiles.render(axis,panel,{compact:true,examples:selection.directions[String(axis)],eligibleCount:selection.eligible_panoramas,screenPreviewWords:true});
    } catch(error) {panel.textContent=error.message;}
  }
  buttons.forEach(button=>button.addEventListener('click',()=>choose(Number(button.dataset.direction))));
  choose(Number(panel.dataset.axis));
})();
