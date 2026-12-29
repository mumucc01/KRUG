// The same material coordinates drive both the moving cut and its airborne surfels.
window.KrugOpening = function(canvas) {
  'use strict';
  const gl=canvas.getContext('webgl2',{alpha:true,antialias:true,powerPreference:'low-power'});
  if(!gl||!window.KRUG_SCENE||!window.KrugRGBD) return null;
  const common=`#version 300 es
  precision highp float;
  uniform vec2 viewport;
  uniform float t, scale, pixel;
  uniform mat3 camera;
  uniform vec3 eye, can;
  uniform mat4 model;
  uniform vec3 albedo;
  uniform int part;
  uniform int kind;
  const float D=3.14;
  const vec3 focus=vec3(0.,-.055,.32);
  vec4 project(vec3 p) {
    vec3 q=camera*(p-focus);
    float depth=D-q.z;
    vec2 ndc=vec2(2.,2.666667)*scale*q.xy;
    return vec4(ndc*D,depth*1.04-1.25,depth);
  }
  float bell(float a){return exp(-a*a);}
  float hash(vec3 p) {
    p=fract(p*.1031);p+=dot(p,p.yzx+33.33);
    return fract((p.x+p.y)*p.z);
  }
  float noise(vec3 p) {
    vec3 i=floor(p), u=fract(p);
    u=u*u*(3.-2.*u);
    vec2 k=mix(vec2(hash(i),hash(i+vec3(0,0,1))),vec2(hash(i+vec3(1,0,0)),hash(i+vec3(1,0,1))),u.x);
    vec2 l=mix(vec2(hash(i+vec3(0,1,0)),hash(i+vec3(0,1,1))),vec2(hash(i+vec3(1,1,0)),hash(i+vec3(1,1,1))),u.x);
    vec2 m=mix(k,l,u.y);
    return mix(m.x,m.y,u.z);
  }
  float peel(vec3 p){
    return 2.54+.75*p.x-.47*p.z+.14*p.y+
      .46*(noise(5.2*p)-.5)+.20*(noise(p*18.)-.5)+.125*(noise(p*58.)-.5);
  }
  vec3 tint(float h){
    vec3 aqua=mix(vec3(.01,.47,.53),vec3(.17,.79,.81),h*2.);
    vec3 blue=mix(vec3(.095,.35,.83),vec3(.465,.35,.98),(h-.52)*3.3);
    return h<.52 ? aqua : h<.84 ? blue : mix(vec3(1.,.39,.16),vec3(1.,.77,.24),(h-.84)*6.);
  }
  `;
  const vs=common+`
  layout(location=0) in vec3 P;
  layout(location=1) in vec3 N;
  layout(location=3) in vec2 uv;
  out vec2 st;
  out vec3 pos, nor, local;
  void main(){
    pos=(model*vec4(P,1.)).xyz;
    st=uv; local=P; nor=mat3(model)*N;
    gl_Position=project(pos);
  }`;
  const fs=common+`
  in vec3 pos,nor,local;
  in vec2 st;
  uniform sampler2D packaging;
  out vec4 frag;
  float band(float x,float a,float b,float f){return smoothstep(a-f,a+f,x)-smoothstep(b-f,b+f,x);}
  void main(){
    float front=t<1.25?1.:peel(pos)-t;
    if(front<0.)discard;
    vec3 N=normalize(nor),V=normalize(eye-pos),R=reflect(-V,N);
    vec3 K=normalize(vec3(-.62,-.56,1.));
    float hemi=.5+.5*N.z;
    float sun=dot(N,K);
    float rim=pow(1.-clamp(dot(N,V),0.,1.),3.);
    float key=band(R.z,.37,.9,.12)*smoothstep(-.16,.66,-R.x);
    float strip=band(R.x,.35,.62,.07)*smoothstep(-.15,.45,R.z);
    float spec=pow(max(0.,dot(R,K)),48.);
    float edge=pow(max(0.,dot(R,normalize(vec3(1.,.8,.85)))),11.);
    vec3 light=mix(vec3(.51,.59,.68),vec3(.94,.96,.955),hemi)+.192*sun+.065*N.y;
    light+=vec3(.055,.027,.0)*max(0.,sun);
    light-=vec3(.115,.10,.074)*bell((R.z+.29)/.29);
    vec3 ink=albedo;
    if(kind>0)ink=texture(packaging,st).rgb;
    vec3 color=ink*light+.084*key+.165*spec+.052*strip;
    if(part==0 && albedo.r<.23){
      color=albedo*(.62+.77*hemi+.45*sun)+vec3(.125,.148,.17)*(key+.6*strip)+.42*spec+.066*edge;
    } else if(kind==1||kind==2) {
      float metal=smoothstep(.197,.217,local.z);
      color=ink*(.832+.235*sun+.069*hemi)+.052*key+.19*spec+.046*strip;
      color=mix(color,ink*(.72+.18*sun+.11*key)+.21*spec+.09*strip,metal);
    } else if(part==3){
      color=ink*(light*.80+.15)+.055*key+.055*strip+.23*spec;
      float side=max(abs(local.x)/.178,abs(local.y)/.216);
      float slope=smoothstep(.77,1.,side);
      color+=vec3(.075,.05,.017)*bell((local.z-.124)/.012)*slope;
      color*=1.-.25*bell((local.z-.138)/.006)*slope;
      if(local.z<.033)color=mix(color,vec3(.53,.75,.84),.62-.42*slope);
      if(local.z>.146)color=mix(color,vec3(.72,.91,1.),.17);
      color*=.84+.16*smoothstep(.0,.17,local.z);
      color*=1.-.28*bell(length(pos.xy-can.xy)/.119)*bell((can.z-pos.z)/.25);
    } else if(albedo.r<.65){
      color+=.35*key+.22*strip+.28*spec;
    }
    color+=vec3(.185,.238,.26)*rim+edge*.18;
    color*=1.-.33*exp(-pos.z*29.);
    color+=.12*bell((pos.z-.02)/.013)*vec3(.17,.5,.52);
    if(front<.14) {
      float x=hash(floor(pos*330.));
      color=mix(color,tint(hash(floor(pos*70.))),.78*bell((front-.034)/.053));
      color+=.64*bell(front/.016);
      if(x*.045>front)discard;
    }
    frag=vec4(color,1.);
  }`;
  const plane=common+`
  void main(){
    vec2 uv=vec2(float((gl_VertexID<<1)&2),float(gl_VertexID&2));
    gl_Position=vec4(uv*2.-1.,.999,1.);
  }`;
  const floorFS=common+`
  out vec4 frag;
  void main(){
    vec2 uv=gl_FragCoord.xy/viewport;
    vec3 ray=transpose(camera)*vec3((uv-.5)*vec2(1.,.75)/scale,-D);
    if(ray.z>-.01) discard;
    vec2 p=eye.xy-ray.xy*eye.z/ray.z;
    vec2 b=abs(p-vec2(0.,-.20))-vec2(.13,.167);
    float d=length(max(b,0.))+min(0.,max(b.x,b.y))-.03;
    float feet=length(vec2(abs(p.x)-.56,p.y-.232));
    float can1=length(p-can.xy),can2=length(p-vec2(.399,-.19));
    float shadow=.44*exp(-max(0.,feet-.107)*55.)+.18*bell(feet/.21)
     +.34*exp(-max(0.,d)*46.)+.125*bell(d/.158)
     +.37*exp(-max(0.,can2-.043)*55.)+.13*bell(can2/.11)
     +.42*exp(-max(0.,can1-.047)/(can.z*.22+.017)-can.z*7.)
     +.155*exp(-2.4*dot(p,p))+.11*bell(length(p-vec2(.12,.21))/.49);
    vec2 cell=p/.056;
    float pts=length((fract(cell+.5)-.5)/max(fwidth(cell),vec2(.0001)));
    float grid=(1.-smoothstep(.34,1.33,pts/pixel))*.34;
    vec2 fade=smoothstep(vec2(0),vec2(.103),min(uv,1.-uv));
    float f=fade.x*fade.y*(1.-smoothstep(.57,1.2,length(p)));
    f*=1.-smoothstep(1.9,3.36,t-p.x*.5);
    float a=min(.72,shadow+grid)*f;
    frag=vec4(vec3(.085,.29,.35)*a,a);
  }`;
  const points=common+`
  layout(location=0) in vec3 P;
  layout(location=1) in vec3 N;
  layout(location=2) in vec4 randoms;
  uniform highp sampler2D rgbd;
  out vec4 rgba;
  mat2 rotate(float a){float c=cos(a),s=sin(a);return mat2(c,s,-s,c);}
  void main() {
    vec3 p=(model*vec4(P,1.)).xyz;
    vec3 n=mat3(model)*N;
    vec4 seed=randoms;
    float age=t-peel(p);
    vec4 clip=project(p);
    vec3 original=clip.xyz/clip.w;
    vec2 coord=seed.xy;
    vec4 texel=texture(rgbd,coord);
    float z=(.55+texel.a*.51);
    vec2 dest=(coord-.5)*vec2(2.,-2.);
    float join=smoothstep(3.06+seed.w*.42,4.87+seed.z*.35,t+.14*(1.-length(dest)));
    float free=smoothstep(-.024,1.05+seed.z*.49,age);
    vec3 q=p-focus;
    vec3 noiseDir=vec3(seed.xyz-.5);
    float swirl=(1.1+seed.w*1.8)*free;
    float h=t+q.x*3.3+q.y*1.3+seed.z;
    q+=free*(.13*n+.43*noiseDir+vec3(.145*cos(h*1.3),.13*sin(h),.12*sin(h*2.)));
    q.xy=rotate(swirl*.74)*q.xy;
    q.xz=rotate(swirl*.43)*q.xz;
    q.yz=rotate(.54*free)*q.yz;
    q+=vec3(.18*free*sin(3.8*h),.04,0.)*free;
    vec4 air=project(q+focus);
    vec3 cloud=air.xyz/air.w;
    float yaw=(1.-join)*.94;
    vec3 obj=vec3(dest*vec2(1.,.75)*z,(.805-z)*2.25);
    obj.xz=rotate(yaw)*obj.xz;
    obj.yz=rotate(.49*yaw)*obj.yz;
    vec2 coords=obj.xy/vec2(1.,.75)/max(.43,.805-obj.z/2.25);
    vec3 ndc=mix(cloud,vec3(coords,.69),join);
    ndc.xy+=vec2(.09*sin(8.*dest.y+t*4.),.10*cos(5.*dest.x+t*2.))*sin(join*3.14159);
    float on=smoothstep(-.08,.025,age);
    float opacity=on*(1.-smoothstep(4.16+seed.z*.42,5.18,t));
    float rim=clamp(dot(n,normalize(eye-p)),.0,1.);
    vec3 pigment=mix(albedo*vec3(.8,.91,1.)*(.71+.21*n.z),tint(seed.z),.40+.44*free);
    pigment=mix(pigment,texel.rgb,smoothstep(.72,1.,join));
    float glint=pow(seed.w,16.);
    float solid=smoothstep(.58,1.,join);
    float fade=smoothstep(.0,.155,1.-max(abs(ndc.x),abs(ndc.y)));
    rgba=vec4(pigment+.13*glint,opacity*mix(fade,1.,solid)*mix(.45+.25*rim+.25*seed.z,.64,solid));
    gl_Position=vec4(ndc.xy,mix(original.z-.002,.15,free),1.);
    gl_PointSize=pixel*mix(1.22+1.12*seed.z+glint*2.9,3.22,solid)*(.48+.52*on);
  }`;
  const dot=common+`
  in vec4 rgba;
  out vec4 frag;
  void main(){
    float a=rgba.a*(1.-smoothstep(.28,.5,length(gl_PointCoord-.5)));
    frag=vec4(rgba.rgb*a,a);
  }`;
  const buffers=[],vaos=[],programs=[];
  function program(vs,fs){
    const id=gl.createProgram();programs.push(id);
    for(const [type,src] of [[gl.VERTEX_SHADER,vs],[gl.FRAGMENT_SHADER,fs]]){
      const shader=gl.createShader(type);
      gl.shaderSource(shader,src);gl.compileShader(shader);
      if(!gl.getShaderParameter(shader,gl.COMPILE_STATUS))throw Error(gl.getShaderInfoLog(shader));
      gl.attachShader(id,shader);gl.deleteShader(shader);
    }
    gl.linkProgram(id);
    if(!gl.getProgramParameter(id,gl.LINK_STATUS))throw Error(gl.getProgramInfoLog(id));
    const u={};
    for(let n=0;n<gl.getProgramParameter(id,gl.ACTIVE_UNIFORMS);n++){
      const {name}=gl.getActiveUniform(id,n);u[name]=gl.getUniformLocation(id,name);
    }
    return {id,u};
  }
  const solid=program(vs,fs), dots=program(points,dot), floor=program(plane,floorFS);
  const scene=window.KrugTabletop(window.KRUG_SCENE);
  function upload(p,n,ix,randoms,texcoords){
    const vao=gl.createVertexArray();vaos.push(vao);gl.bindVertexArray(vao);
    function buffer(target,array){
      const b=gl.createBuffer();buffers.push(b);
      gl.bindBuffer(target,b);gl.bufferData(target,array,gl.STATIC_DRAW);
    }
    [p,n,randoms,texcoords].forEach((array,i)=>{
      if(!array)return;
      buffer(gl.ARRAY_BUFFER,array);gl.enableVertexAttribArray(i);
      gl.vertexAttribPointer(i,i===2?4:i===3?2:3,gl.FLOAT,false,0,0);
    });
    if(ix)buffer(gl.ELEMENT_ARRAY_BUFFER,ix);
    gl.bindVertexArray(null);
    return {vao,count:ix?ix.length:p.length/3};
  }
  // Uniform per-area triangle sampling. The point set is fixed in link space,
  // so moving the wrist cannot slide particles across its surface.
  let state=4949;
  function random(){state=Math.imul(1664525,state)+1013904223>>>0;return state/4294967296;}
  const mobile=canvas.clientWidth<440;
  const density=mobile?5300:8750;
  function sprinkle({positions:p,normals:n,indices:ix}){
    const xyz=[],normal=[],randoms=[];
    for(let i=0;i<ix.length;i+=3){
      const a=ix[i]*3,b=ix[i+1]*3,c=ix[i+2]*3;
      const x=p[b]-p[a],y=p[b+1]-p[a+1],z=p[b+2]-p[a+2];
      const u=p[c]-p[a],v=p[c+1]-p[a+1],w=p[c+2]-p[a+2];
      const count=Math.floor(.5*density*Math.hypot(y*w-z*v,z*u-x*w,x*v-y*u)+random());
      for(let j=0;j<count;j++){
        const r=Math.sqrt(random()),s=random()*r,l=1-r,h=r-s;
        for(let k=0;k<3;k++){
          xyz.push(l*p[a+k]+s*p[b+k]+h*p[c+k]);
          normal.push(l*n[a+k]+s*n[b+k]+h*n[c+k]);
        }
        randoms.push(random(),random(),random(),random());
      }
    }
    return upload(Float32Array.from(xyz),Float32Array.from(normal),null,Float32Array.from(randoms));
  }
  const seen=new Map();
  for(const m of scene.models){
    if(!seen.has(m.mesh))seen.set(m.mesh,upload(m.mesh.positions,m.mesh.normals,m.mesh.indices,null,m.mesh.uv));
    m.surface=seen.get(m.mesh);m.points=sprinkle(m.mesh);
    m.part=['','red','cream','tray'].indexOf(m.rig);
    if(m.part<0)m.part=0;
  }
  const texture=gl.createTexture();
  gl.bindTexture(gl.TEXTURE_2D,texture);
  gl.texImage2D(gl.TEXTURE_2D,0,gl.RGBA,160,120,0,gl.RGBA,gl.UNSIGNED_BYTE,Uint8Array.from(atob(window.KrugRGBD),c=>c.charCodeAt(0)));
  gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_MIN_FILTER,gl.NEAREST);
  gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_MAG_FILTER,gl.NEAREST);
  const inks=window.KrugPrint.map(()=>gl.createTexture());
  const uploaded=inks.map(()=>false);
  function uploadInk(index){
    gl.bindTexture(gl.TEXTURE_2D,inks[index]);
    if(uploaded[index])return;
    const image=window.KrugPrint[index];
    if(image.complete&&image.naturalWidth){
      gl.texImage2D(gl.TEXTURE_2D,0,gl.RGBA,gl.RGBA,gl.UNSIGNED_BYTE,image);
      gl.generateMipmap(gl.TEXTURE_2D);
      gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_MIN_FILTER,gl.LINEAR_MIPMAP_LINEAR);
      uploaded[index]=true;
    }else{
      const color=[[205,30,35,255],[241,237,225,255],[132,190,215,255]][index];
      gl.texImage2D(gl.TEXTURE_2D,0,gl.RGBA,1,1,0,gl.RGBA,gl.UNSIGNED_BYTE,new Uint8Array(color));
      gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_MIN_FILTER,gl.LINEAR);
    }
  }
  const smooth=t=>{t=Math.max(0,Math.min(1,t));return t*t*(3-2*t)};
  const narrow=matchMedia('(max-width:570px)');
  function draw(time){
    const seconds=time/1000;
    // Reach the first flakes earlier, then slow smoothly through the breakup.
    // Scene time 2.52 s marks the completed cloud. lens.js controls playback timing.
    const spreadEnd=2.52;
    const u=Math.min(1,seconds/spreadEnd);
    const t=seconds+(3.45-spreadEnd)*u*(2-u);
    // On phones, keep the outermost elbow in frame as the camera orbits.
    const track=narrow.matches ? (3.5-9.2*smooth((t-.67)/1.2))*(1-smooth((t-3.03)/.92)) : 0;
    canvas.style.setProperty('--track',track+'%');
    const width=Math.max(2,Math.round(Math.min(2048,canvas.clientWidth*Math.min(2.7,Math.max(devicePixelRatio,2)))));
    const height=Math.round(width*.75);
    if(canvas.width!==width||canvas.height!==height){
      canvas.width=width;canvas.height=height;gl.viewport(0,0,width,height);
    }
    const turn=smooth((t+.55)/4.6);
    const angle=-.52+1.15*turn,pitch=.285+.48*turn;
    const ca=Math.cos(angle),sa=Math.sin(angle),ct=Math.cos(pitch),st=Math.sin(pitch);
    const camera=[ca,-sa*st,sa*ct, sa,ca*st,-ca*ct, 0,ct,st];
    const eye=[0,-.055,.32].map((v,i)=>v+3.14*camera[3*i+2]);
    const pose=scene.sample(t);
    function use({id,u}){
      gl.useProgram(id);
      if(u.viewport)gl.uniform2f(u.viewport,width,height);
      gl.uniform1f(u.scale,.54+.03*turn);
      gl.uniform1f(u.pixel,width/510);
      gl.uniform1f(u.t,t);
      gl.uniformMatrix3fv(u.camera,false,camera);
      gl.uniform3fv(u.eye,eye);
      if(u.can)gl.uniform3f(u.can,...pose.red.slice(12,15));
      return u;
    }
    function render(program,isDots){
      const u=use(program);
      gl.bindTexture(gl.TEXTURE_2D,texture);
      for(const m of scene.models){
        const {vao,count}=isDots?m.points:m.surface;
        if(!count)continue;
        gl.uniformMatrix4fv(u.model,false,pose.matrix(m));
        gl.uniform3fv(u.albedo,m.material);
        if(u.part)gl.uniform1i(u.part,m.part);
        const kind=m.mesh.kind||0;
        if(u.kind)gl.uniform1i(u.kind,kind);
        if(!isDots && kind>0)uploadInk(kind-1);
        gl.bindVertexArray(vao);
        if(isDots) gl.drawArrays(gl.POINTS,0,count);
        else gl.drawElements(gl.TRIANGLES,count,gl.UNSIGNED_SHORT,0);
      }
      gl.bindVertexArray(null);
    }
    gl.clear(gl.COLOR_BUFFER_BIT|gl.DEPTH_BUFFER_BIT);
    gl.disable(gl.BLEND);gl.disable(gl.DEPTH_TEST);
    if(t<3.85){
      use(floor);gl.drawArrays(gl.TRIANGLES,0,3);
      gl.enable(gl.DEPTH_TEST);gl.enable(gl.CULL_FACE);render(solid,false);gl.disable(gl.CULL_FACE);
    }
    if(t>1.12){
      gl.depthMask(false);
      gl.enable(gl.BLEND);gl.blendFunc(gl.ONE,gl.ONE_MINUS_SRC_ALPHA);
      render(dots,true);gl.depthMask(true);
    }
  }
  function dispose(){
    for(const vao of vaos)gl.deleteVertexArray(vao);
    for(const b of buffers)gl.deleteBuffer(b);
    for(const p of programs)gl.deleteProgram(p);
    gl.deleteTexture(texture);
    for(const ink of inks)gl.deleteTexture(ink);
  }
  return {draw,dispose};
};
