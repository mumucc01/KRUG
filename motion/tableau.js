// Two opposed Panda workspaces. Local +Z is up, dimensions in metres.
window.KrugTabletop = function(scene) {
  'use strict';
  const {sin,cos,PI}=Math, motion=window.KrugMotion(scene);
  const identity=motion.yaw([0,0,0],0);
  const models=[];
  const add=(mesh,material,rig='table',joint=null,model=identity) => {
    models.push({mesh,material,rig,joint,model});
  };
  const white=[.945,.966,.982],steel=[.59,.676,.73],rubber=[.059,.097,.144];
  for(const m of motion.meshes) {
    if(m.part!=='arm'&&m.part!=='gripper') continue;
    const mat=m.color[0]>.7 ? white : m.color[0]>.4 ? steel : rubber;
    for(const which of ['left','right']) add(m,mat,which,m.joint,m.matrices[0]);
  }
  // Both renderers share the same three RoboTwin meshes and UVs.
  for(const asset of window.KrugProps || []) {
    const decode=(type,key,scale)=>{
      const bytes=atob(asset[key]),data=new Uint8Array(bytes.length);
      for(let i=0;i<bytes.length;i++)data[i]=bytes.charCodeAt(i);
      const src=new type(data.buffer);
      if(!scale)return src;
      const dst=new Float32Array(src.length);
      for(let i=0;i<src.length;i++)dst[i]=src[i]/scale;
      return dst;
    };
    const mesh={name:asset.name,positions:decode(Int16Array,'p',120000), normals:decode(Int8Array,'n',127),indices:decode(Uint16Array,'i'),uv:decode(Uint16Array,"uv",65535),kind:asset.kind};
    add(mesh,asset.color,asset.rig,null,asset.rig==='tray'?motion.yaw([0,-.20,0],0):identity);
  }
  const smooth=t=>{t=Math.max(0,Math.min(1,t));return t*t*(3-2*t)};
  function sample(t){
    const lift=smooth(t/1.6), reach=smooth((t-.66)/1.70);
    const a=[-.396+.332*reach,-.193-.02*reach,.002+.217*lift-.018*reach];
    const b=[.399,-.19,.002];
    const left=motion.solve([a[0]+.26,a[1]-.152,a[2]+.143],-.29+.29*reach,-.0125);
    const right=motion.solve([.26-b[0],.152-b[1],.144+.115*(1-smooth(t/1.75))],-.20,.017-.024*smooth((t-1.48)/.58));
    return {red:motion.yaw(a,0),cream:motion.yaw(b,0),matrix(m){
      if(m.rig==='red'||m.rig==='cream')return this[m.rig];
      if(m.rig==='table'||m.rig==='tray')return m.model;
      const flip=m.rig==='right',p=(flip?right:left)[m.joint]||m.model;
      const mat=p.slice();
      for(let j=0;j<4;j++){
        mat[j*4]*=flip?-1:1;mat[j*4+1]*=flip?-1:1;
      }
      mat[12]+=flip?.26:-.26;
      mat[13]+=.152;
      return mat;
    }};
  }
  return {models,sample};
};
