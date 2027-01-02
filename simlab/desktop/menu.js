(() => {
  const links = [
    ['overview','Overview','layout-dashboard'],['latest','Humanoid lab','camera'],
    ['learned','Learned recovery','brain-circuit'],['dual','Two-item recovery','scan-eye'],['recovery','Grip recovery','hand'],['runs','Experiments','flask-conical'],
    ['replay','Simulation replay','box'],['balance','Balance lab','person-standing'],
    ['workflow','Argo workflow','workflow'],['models','Model registry','boxes'],
    ['artifacts','Artifacts','folder-open'],['guide','Lab guide','book-open'],
    ['imitation','Imitation replay','play'],['push','Push recovery','activity']
  ];
  const paths = { learned:'/learned.html', dual:'/dual.html', recovery:'/', imitation:'/files/imitation.html', push:'/files/push.html' };
  const labels = { overview:'Workspace', workflow:'MLOps', guide:'Learn', imitation:'Replays' };
  function render(active) {
    document.getElementById('nav').innerHTML = links.map(([key,title,icon]) =>
      (labels[key] ? '<div class="group">'+labels[key]+'</div>' : '') +
      '<a href="'+(paths[key] || '/index.html#'+key)+'"'+
      (key===active?' class="active" aria-current="page"':'')+
      '><i data-lucide="'+icon+'"></i>'+title+'</a>').join('');
    window.lucide?.createIcons({attrs:{width:18,height:18}});
  }
  window.renderLocalMenu = render;
  if (location.pathname==='/index.html') return;
  const active = Object.keys(paths).find(key=>paths[key]===location.pathname);
  if (!active) return;
  document.body.classList.add('hasRail',active==='recovery'?'homePage':'replayPage');
  document.body.insertAdjacentHTML('afterbegin','<button id="openMenu" aria-controls="rail" aria-expanded="false">☰ Menu</button><div id="shade"></div><aside id="rail"><a class="brand" href="/index.html#overview"><img src="/assets/mark.svg" alt="" width="30">SimLab</a><nav id="nav" aria-label="SimLab"></nav></aside>');
  const toggle=document.getElementById('openMenu');
  function open(on) {
    document.body.classList.toggle('showRail',on);
    toggle.setAttribute('aria-expanded',String(on));
    if (on) document.querySelector('#nav .active').focus();
    else toggle.focus();
  }
  toggle.onclick=()=>open(!document.body.classList.contains('showRail'));
  document.getElementById('shade').onclick=()=>open(false);
  document.addEventListener('keydown',e=>{if(e.key==='Escape')open(false)});
  render(active);
  // A source checkout may only contain the recovery reports.
  if (active==='learned'||active==='dual'||active==='recovery') {
    fetch('/index.html',{method:'HEAD'}).then(response=>{
      if(response.ok)return;
      document.querySelectorAll('#rail .group,#rail a[href^="/index.html"],#rail a[href^="/files/"]').forEach(a=>a.remove());
    });
  }
})();
