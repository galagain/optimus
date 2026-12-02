#include <EGL/egl.h>
#include <EGL/eglext.h>
#include <GLES2/gl2.h>
#include <fstream>
#include <iostream>
#include <iterator>
#include <stdexcept>

GLuint compile(GLenum type,const char* path) {
    std::ifstream file(path);
    std::string source((std::istreambuf_iterator<char>(file)),{});
    const char* text=source.c_str();
    GLuint shader=glCreateShader(type);
    glShaderSource(shader,1,&text,nullptr);
    glCompileShader(shader);
    GLint success=0;
    glGetShaderiv(shader,GL_COMPILE_STATUS,&success);
    char log[4096];
    if(!success){glGetShaderInfoLog(shader,sizeof(log),nullptr,log);throw std::runtime_error(log);}
    return shader;
}
int main(int argc,char** argv){
    if(argc!=3)return 1;
    auto devices=reinterpret_cast<PFNEGLQUERYDEVICESEXTPROC>(eglGetProcAddress("eglQueryDevicesEXT"));
    auto platform=reinterpret_cast<PFNEGLGETPLATFORMDISPLAYEXTPROC>(eglGetProcAddress("eglGetPlatformDisplayEXT"));
    EGLDisplay display=EGL_NO_DISPLAY;
    EGLDeviceEXT device[16];EGLint count=0;
    if(devices && platform && devices(16,device,&count)){
        for(int i=0;i<count;i++){
            auto candidate=platform(EGL_PLATFORM_DEVICE_EXT,device[i],nullptr);
            if(eglInitialize(candidate,nullptr,nullptr)){display=candidate;break;}
        }
    }
    if(display==EGL_NO_DISPLAY){std::cerr<<"No headless EGL device\n";return 2;}
    eglBindAPI(EGL_OPENGL_ES_API);
    EGLint config_attrib[]={EGL_SURFACE_TYPE,EGL_PBUFFER_BIT,EGL_RENDERABLE_TYPE,EGL_OPENGL_ES2_BIT,EGL_NONE};
    EGLConfig config;EGLint found;
    eglChooseConfig(display,config_attrib,&config,1,&found);
    EGLint surface_attrib[]={EGL_WIDTH,1,EGL_HEIGHT,1,EGL_NONE};
    EGLSurface surface=eglCreatePbufferSurface(display,config,surface_attrib);
    EGLint context_attrib[]={EGL_CONTEXT_CLIENT_VERSION,2,EGL_NONE};
    EGLContext context=eglCreateContext(display,config,EGL_NO_CONTEXT,context_attrib);
    if(!eglMakeCurrent(display,surface,surface,context))return 3;
    GLuint program=glCreateProgram();
    glAttachShader(program,compile(GL_VERTEX_SHADER,argv[1]));
    glAttachShader(program,compile(GL_FRAGMENT_SHADER,argv[2]));
    glLinkProgram(program);GLint linked=0;glGetProgramiv(program,GL_LINK_STATUS,&linked);
    if(!linked){char log[4096];glGetProgramInfoLog(program,sizeof(log),nullptr,log);std::cerr<<log;return 4;}
    std::cout<<"Shaders compiled and linked on "<<glGetString(GL_RENDERER)<<"\n";
    eglMakeCurrent(display,EGL_NO_SURFACE,EGL_NO_SURFACE,EGL_NO_CONTEXT);
    eglDestroyContext(display,context);eglDestroySurface(display,surface);eglTerminate(display);
}
