(function () {
  "use strict";
  // Mesh colour and each cue are evaluated for one animated 3D camera.
  const common = `#version 300 es
  precision highp float;
  uniform vec2 size, origin;  // physical pixels, bottom left origin
  uniform float pixels, density, time, distanceToTarget;
  uniform mat3 basis;
  uniform vec3 target, payload;
  uniform vec4 cue;
  uniform vec2 steer;
  const float bubbleScale=.64, tilt=.546;
  const float TAU=6.283185307;
  vec4 project(vec3 v){
    vec3 p=basis*(v-target);
    float z=distanceToTarget-p.z;
    return vec4((origin*2./size-1.)*z+p.xy*(2.*pixels*distanceToTarget)/size, z*1.04-.85,z);
  }
  float field(vec2 q){
    vec2 p=(q-steer)/bubbleScale;
    p=mat2(cos(tilt),-sin(tilt),sin(tilt),cos(tilt))*p;
    float a=atan(p.y,p.x);
    return length(p*vec2(.77,1.43))-.446-.013*sin(3.*a+.8)-.005*cos(2.*a);
  }
  
  float gauss(float x){return exp(-x*x);}
  `;
  const surfaceVS = common+`
  layout(location=0) in vec3 pos;
  layout(location=1) in vec3 nor;
  uniform mat4 model;
  out vec3 p,n;
  void main(){
    p=(model*vec4(pos,1.)).xyz;n=mat3(model)*nor;
    gl_Position=project(p);
  }`;
  const surfaceFS = common+`
  in vec3 p,n;
  uniform float part;
  uniform vec3 base, eye;
  out vec4 color;
  float band(float x,float a,float b){return smoothstep(a-.07,a+.07,x)-smoothstep(b-.1,b+.04,x);}
  void main(){
    vec2 q=(gl_FragCoord.xy-origin)/pixels;
    vec3 N=normalize(n),V=normalize(eye-p),R=reflect(-V,N);
    vec3 K=normalize(vec3(-.68,-.43,1.0));
    float nv=clamp(dot(N,V),0.,1.), f=pow(1.-nv,2.8);
    float key=dot(N,K);
    float hemi=.5+.5*N.z;
    float shine=band(R.z,.43,.92)*smoothstep(-.3,.8,-R.x);
    float strip=band(R.x,.39,.55)*smoothstep(-.05,.62,R.z);
    float tip=pow(max(.0,dot(R,K)),45.);
    float glow=pow(max(.0,dot(R,normalize(vec3(1.,.75,.4)))),8.);
    vec3 result;
    bool hardware=part<1.5 && base.r<.7;
    {
      vec3 env=mix(vec3(.64,.70,.75),vec3(.89,.92,.92),hemi)+.15*key+.06*N.y;
      env+=vec3(.04,.02,-.008)*max(0.,key);
      env-=vec3(.09,.085,.06)*gauss((R.z+.31)/.29);
      result=env*vec3(.965,.975,.991)+.075*shine+.15*tip+.025*strip;
      if(hardware){
        result=vec3(.055,.085,.128)*(.71+.7*hemi+.4*key)+vec3(.17,.18,.2)*(shine+.45*strip)+.45*tip+.12*glow;
        if(base.r>.4)result+=.25*env;
      }
      if(part==2.){
        result=vec3(1.,.33,.079)*(.83+.21*key+.14*N.z)+vec3(.04,.18,.075)*N.z+.3*tip;
      }
      if(part==3.){
        result=(env*.91+.03)*vec3(.71,.91,.91)+.13*shine+.08*strip+.22*tip;
        result*=.86+.16*smoothstep(0.,.23,p.z);
        result*=1.-.35*gauss(length(p.xy-payload.xy)/.112)*gauss((payload.z-.065-p.z)/.09);
      }
      result+=vec3(.22,.28,.30)*f+glow*.12;
      result*=1.-.27*exp(-p.z*36.);
      // Select a cue inside a moving optical aperture. This is shader colour,
      // not a neural prediction or a physical range measurement.
      float d=field(q);
      vec3 normalColor=.52+.46*(basis*N);
      normalColor=mix(normalColor,vec3(.28,.91,.88),.13);
      normalColor=pow(normalColor,vec3(1.3,1.14,.95));
      float z=clamp(.51-(basis*(p-target)).z*1.03,0.,1.);
      vec3 depth=mix(vec3(1.,.32,.09),vec3(.97,.88,.29),smoothstep(.0,.28,z));
      depth=mix(depth,vec3(.04,.86,.72),smoothstep(.28,.62,z));
      depth=mix(depth,vec3(.13,.22,.62),smoothstep(.62,.99,z));
      vec3 masks=part==2.?vec3(1.,.39,.19):(part==3.?vec3(.09,.70,.61):vec3(.22,.32,.89));
      vec3 xray=cue.x*result+cue.y*depth+cue.z*normalColor+cue.w*masks;
      float region=1.-smoothstep(-.015,.008,d);
      result=mix(result,xray,region);
    }
    color=vec4(result,1.);
  }`;
  const quadVS=common+`
  void main(){
    vec2 uv=vec2(float((gl_VertexID<<1)&2),float(gl_VertexID&2));
    gl_Position=vec4(uv*2.-1.,.999,1.);
  }`;
  const floorFS=common+`
  uniform vec3 eye;
  out vec4 color;
  float box(vec2 v,vec2 halfSize){
    vec2 d=abs(v)-halfSize;
    return length(max(d,0.))+min(max(d.x,d.y),0.);
  }
  void main(){
    vec2 q=(gl_FragCoord.xy-origin)/pixels;
    vec3 dir=transpose(basis)*vec3(q/distanceToTarget,-1.);
    if(dir.z>=-.0001)discard;
    vec2 p=eye.xy-dir.xy*eye.z/dir.z;
    if(length(p)>2.1)discard;
    vec2 a=p-vec2(-.30,.08),b=p-vec2(.24,-.20);
    b=mat2(.951,-.309,.309,.951)*b+vec2(.01236,.03804);
    float base=length(a);
    float basket=box(b,vec2(.257,.193));
    float shadow=.35*exp(-max(0.,base-.102)*51.)+.22*gauss(base/.23)
      +.26*exp(-max(0.,basket)*37.)+.16*gauss(basket/.115)
      +.12*exp(-5.*dot(p,p));
    float lift=max(0.,payload.z-.065);
    vec2 delta=p-payload.xy-lift*vec2(.25,.16);
    float contact=box(mat2(.974,.228,-.228,.974)*delta,vec2(.064));
    shadow+=(.26*exp(-max(0.,contact)/(.012+.32*lift))+.15*gauss(length(delta)/(.108+.2*lift)))
            *exp(-lift*6.)*smoothstep(-.04,.025,basket);
    vec2 spacing=p/.0625;
    float falloff=1.-smoothstep(.37,1.32,length(p));
    float dotSize=length((fract(spacing+.5)-.5)/max(fwidth(spacing),vec2(.0001)));
    float grid=(1.-smoothstep(.35,1.28,dotSize/density))*falloff*.27;
    {
      color=vec4(.14,.30,.37,min(.67,shadow+grid));
    }
  }`;
  // Project the complete lens on a plane in front of the scene. The same
  // screen-space aperture is used for the mesh, film and reflected light.
  const filmVS=common+`
  void main(){
    vec2 corner=vec2(float((gl_VertexID<<1)&2),float(gl_VertexID&2))*2.-1.;
    vec2 q=steer+corner*bubbleScale*vec2(.82,.68);
    gl_Position=vec4((origin+q*pixels)*2./size-1.,-.99,1.);
  }`;
  const filmFS=common+`
  out vec4 color;
  void main(){
    vec2 q=(gl_FragCoord.xy-origin)/pixels;
    float d=field(q);
    if(d>.15)discard;
    vec2 local=q-steer;
    float a=atan(local.y,local.x);
    float nearSide=smoothstep(-.19,.19,dot(local,vec2(sin(tilt),-cos(tilt))));
    // Apparent thickness varies with tilt. Both sides stay in front of the arm.
    float w=(.035+.009*cos(2.*a+time*.68)+.005*sin(a*3.-time*.43))*mix(.87,1.12,nearSide);
    float s=d/w;
    float band=1.-smoothstep(.95,1.035,abs(s));
    float rim=gauss((s-.82)/.14)+gauss((s+.89)/.11);
    float strand=gauss((s+.45+.2*sin(4.*a-time*.89))/.14);
    float l=sin(4.*a+.55*time+1.2*s);
    vec3 spectrum=.77+.23*cos(vec3(1.4,3.6,5.5)+2.*a+1.7*s-.31*time);
    vec3 glass=mix(vec3(.30,.66,.74),spectrum,.63+.30*l);
    glass+=rim*.59+strand*.24+.08*l-.18*gauss((s-.55)/.17);
    glass+=.28*pow(abs(l),12.);
    float edgeAlpha=clamp(band*(.53+.11*s+.30*rim+.18*strand)+.15*gauss(s*.5),0.,1.);
    // A soft offset shadow separates the glass from pale surfaces. Reflect
    // the light source across the upper inside edge without hiding the cue.
    float shadow=.21*gauss((d-w-.010)/.029)*(.48+.52*nearSide);
    float sheen=(1.-smoothstep(-.08,.0,d))*(.022+.115*gauss((d+.09)/.085)*(1.-nearSide));
    float alpha=edgeAlpha+(1.-edgeAlpha)*(shadow+sheen);
    vec3 under=vec3(.055,.23,.30)*shadow+vec3(.88,.99,1.)*sheen;
    color=vec4((glass*edgeAlpha+under*(1.-edgeAlpha))/max(alpha,.0001),alpha);
  }`;
  const moteVS=common+`
  out vec4 tint;
  float hash(float n){return fract(sin(n*23.4)*31783.31);}
  void main(){
    float id=float(gl_VertexID);
    float h=hash(id),g=hash(id+18.912),k=hash(id+51.7);
    float t=time*.49;
    float bright=pow(g,7.);
    vec2 p;
    {
      float a=h*TAU+t*(.37+.32*g);
      float spread=(g-.5)*(.12+.37*pow(k,6.));
      float x=cos(a)*(.65+spread),y=sin(a)*(.30+spread*.82);
      p=mat2(cos(tilt),sin(tilt),-sin(tilt),cos(tilt))*vec2(x,y);
      p=p*bubbleScale+steer;
      p.y+=.029*sin(a*3.2+t*1.8);
      vec3 rgb=mix(vec3(.065,.65,.66),vec3(.38,.47,.87),h);
      if(k>.83)rgb=vec3(1.,.47,.20);
      tint=vec4(rgb,.25+.35*k+.24*bright);
      gl_PointSize=density*(1.28+bright*2.1+.82*k);
    }
    vec2 css=(origin+p*pixels)/size;
    if(size.x<1000.*density && origin.x<size.x*.58) {
      tint.a*=1.-smoothstep(.47,.60,p.y);
      tint.a*=smoothstep(-.79,-.45,p.y);
    } else tint.a*=smoothstep(.43,.55,css.x);
    gl_Position=vec4((origin+p*pixels)*2./size-1.,-.98,1.);
  }`;
  const dotFS=common+`
  in vec4 tint;
  out vec4 color;
  void main(){
    float r=length(gl_PointCoord-.5);
    color=vec4(tint.rgb,tint.a*(1.-smoothstep(.21,.5,r)));
  }`;

  window.KrugStudio=function(canvas,scene){
    const gl=canvas.getContext('webgl2',{alpha:true,antialias:true,powerPreference:"low-power"});
    if(!gl||!scene) return null;
    function program(vs,fs){
      const id=gl.createProgram();
      for(const [kind,src] of [[gl.VERTEX_SHADER,vs],[gl.FRAGMENT_SHADER,fs]]){
        const shader=gl.createShader(kind);
        gl.shaderSource(shader,src);
        gl.compileShader(shader);
        if(!gl.getShaderParameter(shader,gl.COMPILE_STATUS))throw Error(gl.getShaderInfoLog(shader));
        gl.attachShader(id,shader);gl.deleteShader(shader);
      }
      gl.linkProgram(id);
      if(!gl.getProgramParameter(id,gl.LINK_STATUS))throw Error(gl.getProgramInfoLog(id));
      const loc={};
      for(let n=0;n<gl.getProgramParameter(id,gl.ACTIVE_UNIFORMS);n++){
        const {name}=gl.getActiveUniform(id,n);
        loc[name]=gl.getUniformLocation(id,name);
      }
      return {id,loc};
    }
    const mesh=program(surfaceVS,surfaceFS),beads=program(moteVS,dotFS);
    const floor=program(quadVS,floorFS),film=program(filmVS,filmFS);

    function upload(pos,norm,ix){
      const id=gl.createVertexArray();
      gl.bindVertexArray(id);
      for(const [attr,arr] of [[0,pos],[1,norm]]){
        gl.bindBuffer(gl.ARRAY_BUFFER,gl.createBuffer());
        gl.bufferData(gl.ARRAY_BUFFER,arr,gl.STATIC_DRAW);
        gl.enableVertexAttribArray(attr);
        gl.vertexAttribPointer(attr,3,gl.FLOAT,false,0,0);
      }
      if(ix){
        gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER,gl.createBuffer());
        gl.bufferData(gl.ELEMENT_ARRAY_BUFFER,ix,gl.STATIC_DRAW);
      }
      gl.bindVertexArray(null);
      return {id,count:ix?ix.length:pos.length/3};
    }
    const motion=window.KrugMotion(scene);
    const objects=motion.meshes.map(m=>({
      ...m,solid:upload(m.positions,m.normals,m.indices),
      category:['arm','gripper','cube','basket'].indexOf(m.part)
    }));
    gl.clearColor(0,0,0,0);
    function draw(state){
      const {w,h,dpr,cx,cy,scale,clock,angle,pitch,channel,steer}=state;
      const pose=motion.sample(clock);

      if(canvas.width!==w || canvas.height!==h){
        canvas.width=w;canvas.height=h;
        gl.viewport(0,0,w,h);
      }
      const distance=2.15;
      const ca=Math.cos(angle),sa=Math.sin(angle),ct=Math.cos(pitch),st=Math.sin(pitch);
      const basis=[ca,-sa*st,sa*ct, sa,ca*st,-ca*ct, 0,ct,st];
      const target=[.013,-.063,.319];
      const eye=target.map((t,i)=>t+basis[i*3+2]*distance);
      function use(obj){
        const u=obj.loc;
        gl.useProgram(obj.id);
        if(u.size)gl.uniform2f(u.size,w,h);
        if(u.origin)gl.uniform2f(u.origin,cx,cy);
        if(u.pixels)gl.uniform1f(u.pixels,scale);
        if(u.time)gl.uniform1f(u.time,clock+12.62);
        if(u.density)gl.uniform1f(u.density,dpr);
        if(u.basis)gl.uniformMatrix3fv(u.basis,false,basis);
        if(u.target)gl.uniform3fv(u.target,target);
        if(u.payload)gl.uniform3f(u.payload,pose.cube[12],pose.cube[13],pose.cube[14]);
        if(u.distanceToTarget)gl.uniform1f(u.distanceToTarget,distance);
        if(u.eye)gl.uniform3fv(u.eye,eye);
        if(u.cue)gl.uniform4fv(u.cue,channel);
        if(u.steer)gl.uniform2fv(u.steer,steer);
        return u;
      }
      const blend=()=> {
        gl.enable(gl.BLEND);
        gl.blendFuncSeparate(gl.SRC_ALPHA,gl.ONE_MINUS_SRC_ALPHA,gl.ONE,gl.ONE_MINUS_SRC_ALPHA);
      };
      const quad=()=>gl.drawArrays(gl.TRIANGLES,0,3);
      gl.clear(gl.COLOR_BUFFER_BIT|gl.DEPTH_BUFFER_BIT);
      gl.disable(gl.DEPTH_TEST);gl.disable(gl.CULL_FACE);gl.bindVertexArray(null);
      blend();use(floor);quad();
      gl.disable(gl.BLEND);gl.enable(gl.DEPTH_TEST);gl.enable(gl.CULL_FACE);
      const u=use(mesh);
      for(const model of objects){
        const {solid,joint,matrices,color,category}=model;
        gl.uniformMatrix4fv(u.model,false,pose[joint] || matrices[0]);
        gl.uniform1f(u.part,category);
        gl.uniform3fv(u.base,color);
        gl.bindVertexArray(solid.id);
        gl.drawElements(gl.TRIANGLES,solid.count,gl.UNSIGNED_SHORT,0);
      }
      gl.bindVertexArray(null);
      // Resolve all 3D occlusion before compositing any part of the bubble.
      gl.disable(gl.DEPTH_TEST);gl.disable(gl.CULL_FACE);blend();
      use(beads);
      gl.drawArrays(gl.POINTS,0,1020);
      use(film);quad();
    }
    return {draw};
  };
})();
