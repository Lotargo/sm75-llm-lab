#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <dxgi1_6.h>
#include <d3d12.h>
#include <atomic>
#include <cstdio>
#include <cstdarg>
#include <cstring>
#include <mutex>
#include <tlhelp32.h>
#include <unordered_set>

static HMODULE g_selfModule = nullptr;
static INIT_ONCE g_dxgiInitOnce = INIT_ONCE_STATIC_INIT;

// ============================================================================
// Logging Helper (Thread-safe, writes next to dxgi.dll instead of CWD)
// ============================================================================
static void LogArbiter(const char* fmt, ...)
{
    static std::mutex s_logMutex;
    static FILE* s_logFile = nullptr;
    static bool s_initialized = false;

    std::lock_guard<std::mutex> lock(s_logMutex);
    if (!s_initialized)
    {
        char logPath[MAX_PATH] = "sm75_arbiter.log";
        if (g_selfModule)
        {
            DWORD len = GetModuleFileNameA(g_selfModule, logPath, MAX_PATH);
            if (len > 0 && len < MAX_PATH)
            {
                char* slash = strrchr(logPath, '\\');
                if (slash)
                {
                    *(slash + 1) = '\0';
                    strncat_s(logPath, sizeof(logPath), "sm75_arbiter.log", _TRUNCATE);
                }
            }
        }
        s_logFile = fopen(logPath, "w");
        s_initialized = true;
    }
    if (s_logFile)
    {
        va_list args;
        va_start(args, fmt);
        vfprintf(s_logFile, fmt, args);
        fprintf(s_logFile, "\n");
        fflush(s_logFile);
        va_end(args);
    }
}

// ============================================================================
// Real DXGI Function Pointers (Resolved Upfront - Zero Register Corruption)
// ============================================================================
extern "C" {
    HMODULE g_realDxgi = nullptr;
    void EnsureRealDxgiLoaded();

    FARPROC pfn_ApplyCompatResolutionQuirking = nullptr;
    FARPROC pfn_CompatString = nullptr;
    FARPROC pfn_CompatValue = nullptr;
    FARPROC pfn_DXGIDumpJournal = nullptr;
    FARPROC pfn_PIXBeginCapture = nullptr;
    FARPROC pfn_PIXEndCapture = nullptr;
    FARPROC pfn_PIXGetCaptureState = nullptr;
    FARPROC pfn_SetAppCompatStringPointer = nullptr;
    FARPROC pfn_UpdateHMDEmulationStatus = nullptr;
    FARPROC pfn_DXGID3D10CreateDevice = nullptr;
    FARPROC pfn_DXGID3D10CreateLayeredDevice = nullptr;
    FARPROC pfn_DXGID3D10GetLayeredDeviceSize = nullptr;
    FARPROC pfn_DXGID3D10RegisterLayers = nullptr;
    FARPROC pfn_DXGIDisableVBlankVirtualization = nullptr;
    FARPROC pfn_DXGIReportAdapterConfiguration = nullptr;
}

typedef HRESULT (WINAPI *PFN_CreateDXGIFactory)(REFIID, void**);
typedef HRESULT (WINAPI *PFN_CreateDXGIFactory1)(REFIID, void**);
typedef HRESULT (WINAPI *PFN_CreateDXGIFactory2)(UINT, REFIID, void**);
typedef HRESULT (WINAPI *PFN_DXGIGetDebugInterface1)(UINT, REFIID, void**);
typedef HRESULT (WINAPI *PFN_DXGIDeclareAdapterRemovalSupport)();

static PFN_CreateDXGIFactory g_pfnCreateDXGIFactory = nullptr;
static PFN_CreateDXGIFactory1 g_pfnCreateDXGIFactory1 = nullptr;
static PFN_CreateDXGIFactory2 g_pfnCreateDXGIFactory2 = nullptr;
static PFN_DXGIGetDebugInterface1 g_pfnDXGIGetDebugInterface1 = nullptr;
static PFN_DXGIDeclareAdapterRemovalSupport g_pfnDXGIDeclareAdapterRemovalSupport = nullptr;

static HRESULT WINAPI DxgiUnsupportedStub() {
    return DXGI_ERROR_UNSUPPORTED;
}

static BOOL CALLBACK InitRealDxgiCallback(PINIT_ONCE, PVOID, PVOID*)
{
    WCHAR sysPath[MAX_PATH];
    GetSystemDirectoryW(sysPath, MAX_PATH);
    wcscat_s(sysPath, L"\\dxgi.dll");
    g_realDxgi = LoadLibraryW(sysPath);
    if (!g_realDxgi) {
        LogArbiter("[FATAL] Failed to load System32 dxgi.dll");
        return TRUE;
    }

    // Direct interface constructors
    g_pfnCreateDXGIFactory = (PFN_CreateDXGIFactory)GetProcAddress(g_realDxgi, "CreateDXGIFactory");
    g_pfnCreateDXGIFactory1 = (PFN_CreateDXGIFactory1)GetProcAddress(g_realDxgi, "CreateDXGIFactory1");
    g_pfnCreateDXGIFactory2 = (PFN_CreateDXGIFactory2)GetProcAddress(g_realDxgi, "CreateDXGIFactory2");
    g_pfnDXGIGetDebugInterface1 = (PFN_DXGIGetDebugInterface1)GetProcAddress(g_realDxgi, "DXGIGetDebugInterface1");
    g_pfnDXGIDeclareAdapterRemovalSupport = (PFN_DXGIDeclareAdapterRemovalSupport)GetProcAddress(g_realDxgi, "DXGIDeclareAdapterRemovalSupport");

    // Resolve all 15 forwarded exports upfront to guarantee zero register clobbering in trampolines
#define RESOLVE_PFN(name) \
    pfn_##name = GetProcAddress(g_realDxgi, #name); \
    if (!pfn_##name) pfn_##name = (FARPROC)DxgiUnsupportedStub

    RESOLVE_PFN(ApplyCompatResolutionQuirking);
    RESOLVE_PFN(CompatString);
    RESOLVE_PFN(CompatValue);
    RESOLVE_PFN(DXGIDumpJournal);
    RESOLVE_PFN(PIXBeginCapture);
    RESOLVE_PFN(PIXEndCapture);
    RESOLVE_PFN(PIXGetCaptureState);
    RESOLVE_PFN(SetAppCompatStringPointer);
    RESOLVE_PFN(UpdateHMDEmulationStatus);
    RESOLVE_PFN(DXGID3D10CreateDevice);
    RESOLVE_PFN(DXGID3D10CreateLayeredDevice);
    RESOLVE_PFN(DXGID3D10GetLayeredDeviceSize);
    RESOLVE_PFN(DXGID3D10RegisterLayers);
    RESOLVE_PFN(DXGIDisableVBlankVirtualization);
    RESOLVE_PFN(DXGIReportAdapterConfiguration);
#undef RESOLVE_PFN

    LogArbiter("[SM75-Arbiter] Loaded System32 dxgi.dll v1.6+ successfully (15 forwarded exports resolved).");
    return TRUE;
}

extern "C" void EnsureRealDxgiLoaded()
{
    InitOnceExecuteOnce(&g_dxgiInitOnce, InitRealDxgiCallback, nullptr, nullptr);
}

// Forward declarations
class ProxyDXGIFactory;
class ProxyDXGIAdapter;
class ProxyDXGISwapChain;

// ============================================================================
// Background Thread Topology Arbiter for Intel i7-10750H (6C/12T Comet Lake)
// Continuous Lifecycle Monitor: stays active across all match and stage loads
// ============================================================================
typedef HRESULT (WINAPI *PFN_GetThreadDescription)(HANDLE, PWSTR*);
static PFN_GetThreadDescription g_pfnGetThreadDescription = nullptr;
static std::atomic<bool> s_arbiterRunning{true};
static std::atomic<DWORD> g_gameThreadTid{0};
static std::atomic<DWORD> g_renderThreadTid{0};
static std::atomic<DWORD> g_rhiThreadTid{0};

static DWORD WINAPI ThreadArbiterRoutine(LPVOID)
{
    EnsureRealDxgiLoaded();
    LogArbiter("================================================================");
    LogArbiter("[SM75-Arbiter] Tekken 8 SM75 Hardware Proxy Arbiter v2.8 (Clean Production) Loaded");
    LogArbiter("[SM75-Arbiter] Intel Comet Lake (6C/12T) Topology Governor Active");
    LogArbiter("================================================================");
    HMODULE hKernel = GetModuleHandleW(L"kernel32.dll");
    if (hKernel) {
        g_pfnGetThreadDescription = (PFN_GetThreadDescription)GetProcAddress(hKernel, "GetThreadDescription");
    }

    DWORD currentPid = GetCurrentProcessId();
    std::unordered_set<DWORD> pinnedThreads;

    // Monitor threads actively during engine startup, map transitions, and matches
    while (s_arbiterRunning.load(std::memory_order_relaxed))
    {
        Sleep(2000);
        HANDLE hSnap = CreateToolhelp32Snapshot(TH32CS_SNAPTHREAD, 0);
        if (hSnap == INVALID_HANDLE_VALUE) continue;

        THREADENTRY32 te;
        te.dwSize = sizeof(te);
        if (Thread32First(hSnap, &te))
        {
            do {
                if (te.th32OwnerProcessID == currentPid)
                {
                    if (pinnedThreads.find(te.th32ThreadID) != pinnedThreads.end()) {
                        continue;
                    }

                    HANDLE hThread = OpenThread(
                        THREAD_SET_INFORMATION | THREAD_SET_LIMITED_INFORMATION | THREAD_QUERY_LIMITED_INFORMATION,
                        FALSE,
                        te.th32ThreadID
                    );
                    if (hThread)
                    {
                        PWSTR threadDesc = nullptr;
                        if (g_pfnGetThreadDescription && SUCCEEDED(g_pfnGetThreadDescription(hThread, &threadDesc)) && threadDesc)
                        {
                            if (wcslen(threadDesc) > 0)
                            {
                                if (wcscmp(threadDesc, L"GameThread") == 0)
                                {
                                    g_gameThreadTid.store(te.th32ThreadID, std::memory_order_relaxed);
                                    SetThreadAffinityMask(hThread, 0x00C); // Core 1 (LP 2 & 3)
                                    SetThreadPriority(hThread, THREAD_PRIORITY_ABOVE_NORMAL);
                                    LogArbiter("[SM75-Arbiter] Pinned GameThread TID: %lu -> Core 1 (Mask 0x00C, ABOVE_NORMAL)", te.th32ThreadID);
                                    pinnedThreads.insert(te.th32ThreadID);
                                }
                                else if (wcsstr(threadDesc, L"RenderThread") == threadDesc)
                                {
                                    g_renderThreadTid.store(te.th32ThreadID, std::memory_order_relaxed);
                                    SetThreadAffinityMask(hThread, 0x030); // Core 2 (LP 4 & 5)
                                    SetThreadPriority(hThread, THREAD_PRIORITY_ABOVE_NORMAL);
                                    LogArbiter("[SM75-Arbiter] Pinned RenderThread '%ls' TID: %lu -> Core 2 (Mask 0x030, ABOVE_NORMAL)", threadDesc, te.th32ThreadID);
                                    pinnedThreads.insert(te.th32ThreadID);
                                }
                                else if (wcscmp(threadDesc, L"RHIThread") == 0)
                                {
                                    g_rhiThreadTid.store(te.th32ThreadID, std::memory_order_relaxed);
                                    SetThreadAffinityMask(hThread, 0x0C0); // Core 3 (LP 6 & 7)
                                    SetThreadPriority(hThread, THREAD_PRIORITY_ABOVE_NORMAL);
                                    LogArbiter("[SM75-Arbiter] Pinned RHIThread TID: %lu -> Core 3 (Mask 0x0C0, ABOVE_NORMAL)", te.th32ThreadID);
                                    pinnedThreads.insert(te.th32ThreadID);
                                }
                                else if (wcsstr(threadDesc, L"Audio") || wcsstr(threadDesc, L"AkAudio") || wcsstr(threadDesc, L"Wwise"))
                                {
                                    SetThreadAffinityMask(hThread, 0x003); // Core 0 (LP 0 & 1)
                                    SetThreadPriority(hThread, THREAD_PRIORITY_ABOVE_NORMAL);
                                    LogArbiter("[SM75-Arbiter] Pinned AudioThread '%ls' TID: %lu -> Core 0 (Mask 0x003, ABOVE_NORMAL)", threadDesc, te.th32ThreadID);
                                    pinnedThreads.insert(te.th32ThreadID);
                                }
                                // Do NOT pin Worker/TaskGraph/Chaos threads to Cores 4-5!
                                // Telemetry (arbiter_v23_4k_perf) showed 116 stalls vs 45 stock because
                                // 20 asset/decompression/PSO workers queued onto just 2 cores during character/stage loads.
                                // Leaving workers unpinned lets them burst across all 6C/12T (0xFFF).
                            }
                            LocalFree(threadDesc);
                        }
                        CloseHandle(hThread);
                    }
                }
            } while (Thread32Next(hSnap, &te));
        }
        CloseHandle(hSnap);
    }
    return 0;
}

// ============================================================================
// ProxyDXGISwapChain
// ============================================================================
class ProxyDXGISwapChain : public IDXGISwapChain4
{
private:
    std::atomic<ULONG> m_refCount{1};
    IDXGISwapChain* m_real{nullptr};
    IDXGISwapChain1* m_real1{nullptr};
    IDXGISwapChain2* m_real2{nullptr};
    IDXGISwapChain3* m_real3{nullptr};
    IDXGISwapChain4* m_real4{nullptr};

public:
    ProxyDXGISwapChain(IDXGISwapChain* real, ProxyDXGIFactory* = nullptr);
    virtual ~ProxyDXGISwapChain();

    // IUnknown
    HRESULT STDMETHODCALLTYPE QueryInterface(REFIID riid, void** ppvObject) override
    {
        if (!ppvObject) return E_POINTER;
        if (riid == __uuidof(IUnknown) ||
            riid == __uuidof(IDXGIObject) ||
            riid == __uuidof(IDXGIDeviceSubObject) ||
            riid == __uuidof(IDXGISwapChain) ||
            (riid == __uuidof(IDXGISwapChain1) && m_real1) ||
            (riid == __uuidof(IDXGISwapChain2) && m_real2) ||
            (riid == __uuidof(IDXGISwapChain3) && m_real3) ||
            (riid == __uuidof(IDXGISwapChain4) && m_real4))
        {
            AddRef();
            *ppvObject = this;
            return S_OK;
        }
        return m_real->QueryInterface(riid, ppvObject);
    }

    ULONG STDMETHODCALLTYPE AddRef() override { return ++m_refCount; }
    ULONG STDMETHODCALLTYPE Release() override {
        ULONG r = --m_refCount;
        if (r == 0) delete this;
        return r;
    }

    // IDXGIObject
    HRESULT STDMETHODCALLTYPE SetPrivateData(REFGUID Name, UINT DataSize, const void* pData) override { return m_real->SetPrivateData(Name, DataSize, pData); }
    HRESULT STDMETHODCALLTYPE SetPrivateDataInterface(REFGUID Name, const IUnknown* pUnknown) override { return m_real->SetPrivateDataInterface(Name, pUnknown); }
    HRESULT STDMETHODCALLTYPE GetPrivateData(REFGUID Name, UINT* pDataSize, void* pData) override { return m_real->GetPrivateData(Name, pDataSize, pData); }
    HRESULT STDMETHODCALLTYPE GetParent(REFIID riid, void** ppParent) override;

    // IDXGIDeviceSubObject
    HRESULT STDMETHODCALLTYPE GetDevice(REFIID riid, void** ppDevice) override { return m_real->GetDevice(riid, ppDevice); }

    // IDXGISwapChain
    HRESULT STDMETHODCALLTYPE Present(UINT SyncInterval, UINT Flags) override { return m_real->Present(SyncInterval, Flags); }
    HRESULT STDMETHODCALLTYPE GetBuffer(UINT Buffer, REFIID riid, void** ppSurface) override { return m_real->GetBuffer(Buffer, riid, ppSurface); }
    HRESULT STDMETHODCALLTYPE SetFullscreenState(BOOL Fullscreen, IDXGIOutput* pTarget) override {
        LogArbiter("[SM75-Arbiter] SetFullscreenState: Fullscreen=%d pTarget=%p", Fullscreen, pTarget);
        return m_real->SetFullscreenState(Fullscreen, pTarget);
    }
    HRESULT STDMETHODCALLTYPE GetFullscreenState(BOOL* pFullscreen, IDXGIOutput** ppTarget) override { return m_real->GetFullscreenState(pFullscreen, ppTarget); }
    HRESULT STDMETHODCALLTYPE GetDesc(DXGI_SWAP_CHAIN_DESC* pDesc) override { return m_real->GetDesc(pDesc); }
    HRESULT STDMETHODCALLTYPE ResizeBuffers(UINT BufferCount, UINT Width, UINT Height, DXGI_FORMAT NewFormat, UINT SwapChainFlags) override {
        LogArbiter("[SM75-Arbiter] ResizeBuffers: %ux%u Format=%u BufferCount=%u Flags=0x%x", Width, Height, NewFormat, BufferCount, SwapChainFlags);
        return m_real->ResizeBuffers(BufferCount, Width, Height, NewFormat, SwapChainFlags);
    }
    HRESULT STDMETHODCALLTYPE ResizeTarget(const DXGI_MODE_DESC* pNewTargetParameters) override {
        if (pNewTargetParameters) {
            LogArbiter("[SM75-Arbiter] ResizeTarget: %ux%u @ %u/%u Hz",
                       pNewTargetParameters->Width, pNewTargetParameters->Height,
                       pNewTargetParameters->RefreshRate.Numerator,
                       pNewTargetParameters->RefreshRate.Denominator);
        }
        return m_real->ResizeTarget(pNewTargetParameters);
    }
    HRESULT STDMETHODCALLTYPE GetContainingOutput(IDXGIOutput** ppOutput) override { return m_real->GetContainingOutput(ppOutput); }
    HRESULT STDMETHODCALLTYPE GetFrameStatistics(DXGI_FRAME_STATISTICS* pStats) override { return m_real->GetFrameStatistics(pStats); }
    HRESULT STDMETHODCALLTYPE GetLastPresentCount(UINT* pLastPresentCount) override { return m_real->GetLastPresentCount(pLastPresentCount); }

    // IDXGISwapChain1
    HRESULT STDMETHODCALLTYPE GetDesc1(DXGI_SWAP_CHAIN_DESC1* pDesc) override { return m_real1 ? m_real1->GetDesc1(pDesc) : E_FAIL; }
    HRESULT STDMETHODCALLTYPE GetFullscreenDesc(DXGI_SWAP_CHAIN_FULLSCREEN_DESC* pDesc) override { return m_real1 ? m_real1->GetFullscreenDesc(pDesc) : E_FAIL; }
    HRESULT STDMETHODCALLTYPE GetHwnd(HWND* pHwnd) override { return m_real1 ? m_real1->GetHwnd(pHwnd) : E_FAIL; }
    HRESULT STDMETHODCALLTYPE GetCoreWindow(REFIID refiid, void** ppUnk) override { return m_real1 ? m_real1->GetCoreWindow(refiid, ppUnk) : E_FAIL; }
    HRESULT STDMETHODCALLTYPE Present1(UINT SyncInterval, UINT PresentFlags, const DXGI_PRESENT_PARAMETERS* pPresentParameters) override {
        return m_real1 ? m_real1->Present1(SyncInterval, PresentFlags, pPresentParameters) : m_real->Present(SyncInterval, PresentFlags);
    }
    BOOL STDMETHODCALLTYPE IsTemporaryMonoSupported() override { return m_real1 ? m_real1->IsTemporaryMonoSupported() : FALSE; }
    HRESULT STDMETHODCALLTYPE GetRestrictToOutput(IDXGIOutput** ppRestrictToOutput) override { return m_real1 ? m_real1->GetRestrictToOutput(ppRestrictToOutput) : E_FAIL; }
    HRESULT STDMETHODCALLTYPE SetBackgroundColor(const DXGI_RGBA* pColor) override { return m_real1 ? m_real1->SetBackgroundColor(pColor) : E_FAIL; }
    HRESULT STDMETHODCALLTYPE GetBackgroundColor(DXGI_RGBA* pColor) override { return m_real1 ? m_real1->GetBackgroundColor(pColor) : E_FAIL; }
    HRESULT STDMETHODCALLTYPE SetRotation(DXGI_MODE_ROTATION Rotation) override { return m_real1 ? m_real1->SetRotation(Rotation) : E_FAIL; }
    HRESULT STDMETHODCALLTYPE GetRotation(DXGI_MODE_ROTATION* pRotation) override { return m_real1 ? m_real1->GetRotation(pRotation) : E_FAIL; }

    // IDXGISwapChain2
    HRESULT STDMETHODCALLTYPE SetSourceSize(UINT Width, UINT Height) override { return m_real2 ? m_real2->SetSourceSize(Width, Height) : E_FAIL; }
    HRESULT STDMETHODCALLTYPE GetSourceSize(UINT* pWidth, UINT* pHeight) override { return m_real2 ? m_real2->GetSourceSize(pWidth, pHeight) : E_FAIL; }
    HRESULT STDMETHODCALLTYPE SetMaximumFrameLatency(UINT MaxLatency) override { return m_real2 ? m_real2->SetMaximumFrameLatency(MaxLatency) : E_FAIL; }
    HRESULT STDMETHODCALLTYPE GetMaximumFrameLatency(UINT* pMaxLatency) override { return m_real2 ? m_real2->GetMaximumFrameLatency(pMaxLatency) : E_FAIL; }
    HANDLE STDMETHODCALLTYPE GetFrameLatencyWaitableObject() override { return m_real2 ? m_real2->GetFrameLatencyWaitableObject() : NULL; }
    HRESULT STDMETHODCALLTYPE SetMatrixTransform(const DXGI_MATRIX_3X2_F* pMatrix) override { return m_real2 ? m_real2->SetMatrixTransform(pMatrix) : E_FAIL; }
    HRESULT STDMETHODCALLTYPE GetMatrixTransform(DXGI_MATRIX_3X2_F* pMatrix) override { return m_real2 ? m_real2->GetMatrixTransform(pMatrix) : E_FAIL; }

    // IDXGISwapChain3
    UINT STDMETHODCALLTYPE GetCurrentBackBufferIndex() override { return m_real3 ? m_real3->GetCurrentBackBufferIndex() : 0; }
    HRESULT STDMETHODCALLTYPE CheckColorSpaceSupport(DXGI_COLOR_SPACE_TYPE ColorSpace, UINT* pColorSpaceSupport) override { return m_real3 ? m_real3->CheckColorSpaceSupport(ColorSpace, pColorSpaceSupport) : E_FAIL; }
    HRESULT STDMETHODCALLTYPE SetColorSpace1(DXGI_COLOR_SPACE_TYPE ColorSpace) override { return m_real3 ? m_real3->SetColorSpace1(ColorSpace) : E_FAIL; }
    HRESULT STDMETHODCALLTYPE ResizeBuffers1(UINT BufferCount, UINT Width, UINT Height, DXGI_FORMAT Format, UINT SwapChainFlags, const UINT* pCreationNodeMask, IUnknown* const* ppPresentQueue) override {
        LogArbiter("[SM75-Arbiter] ResizeBuffers1: %ux%u Format=%u BufferCount=%u Flags=0x%x", Width, Height, Format, BufferCount, SwapChainFlags);
        return m_real3 ? m_real3->ResizeBuffers1(BufferCount, Width, Height, Format, SwapChainFlags, pCreationNodeMask, ppPresentQueue) : E_FAIL;
    }

    // IDXGISwapChain4
    HRESULT STDMETHODCALLTYPE SetHDRMetaData(DXGI_HDR_METADATA_TYPE Type, UINT Size, void* pMetaData) override {
        return m_real4 ? m_real4->SetHDRMetaData(Type, Size, pMetaData) : E_FAIL;
    }
};

// ============================================================================
// ProxyDXGIAdapter
// ============================================================================
class ProxyDXGIAdapter : public IDXGIAdapter4
{
private:
    std::atomic<ULONG> m_refCount{1};
    IDXGIAdapter* m_real{nullptr};
    IDXGIAdapter1* m_real1{nullptr};
    IDXGIAdapter2* m_real2{nullptr};
    IDXGIAdapter3* m_real3{nullptr};
    IDXGIAdapter4* m_real4{nullptr};

public:
    ProxyDXGIAdapter(IDXGIAdapter* real, ProxyDXGIFactory* = nullptr);
    virtual ~ProxyDXGIAdapter();

    HRESULT STDMETHODCALLTYPE QueryInterface(REFIID riid, void** ppvObject) override
    {
        if (!ppvObject) return E_POINTER;
        if (riid == __uuidof(IUnknown) ||
            riid == __uuidof(IDXGIObject) ||
            riid == __uuidof(IDXGIAdapter) ||
            (riid == __uuidof(IDXGIAdapter1) && m_real1) ||
            (riid == __uuidof(IDXGIAdapter2) && m_real2) ||
            (riid == __uuidof(IDXGIAdapter3) && m_real3) ||
            (riid == __uuidof(IDXGIAdapter4) && m_real4))
        {
            AddRef();
            *ppvObject = this;
            return S_OK;
        }
        return m_real->QueryInterface(riid, ppvObject);
    }

    ULONG STDMETHODCALLTYPE AddRef() override { return ++m_refCount; }
    ULONG STDMETHODCALLTYPE Release() override {
        ULONG r = --m_refCount;
        if (r == 0) delete this;
        return r;
    }

    HRESULT STDMETHODCALLTYPE SetPrivateData(REFGUID Name, UINT DataSize, const void* pData) override { return m_real->SetPrivateData(Name, DataSize, pData); }
    HRESULT STDMETHODCALLTYPE SetPrivateDataInterface(REFGUID Name, const IUnknown* pUnknown) override { return m_real->SetPrivateDataInterface(Name, pUnknown); }
    HRESULT STDMETHODCALLTYPE GetPrivateData(REFGUID Name, UINT* pDataSize, void* pData) override { return m_real->GetPrivateData(Name, pDataSize, pData); }
    HRESULT STDMETHODCALLTYPE GetParent(REFIID riid, void** ppParent) override;

    HRESULT STDMETHODCALLTYPE EnumOutputs(UINT Output, IDXGIOutput** ppOutput) override { return m_real->EnumOutputs(Output, ppOutput); }
    HRESULT STDMETHODCALLTYPE GetDesc(DXGI_ADAPTER_DESC* pDesc) override { return m_real->GetDesc(pDesc); }
    HRESULT STDMETHODCALLTYPE CheckInterfaceSupport(REFGUID InterfaceName, LARGE_INTEGER* pUMDVersion) override { return m_real->CheckInterfaceSupport(InterfaceName, pUMDVersion); }
    HRESULT STDMETHODCALLTYPE GetDesc1(DXGI_ADAPTER_DESC1* pDesc) override { return m_real1 ? m_real1->GetDesc1(pDesc) : E_FAIL; }
    HRESULT STDMETHODCALLTYPE GetDesc2(DXGI_ADAPTER_DESC2* pDesc) override { return m_real2 ? m_real2->GetDesc2(pDesc) : E_FAIL; }
    HRESULT STDMETHODCALLTYPE RegisterHardwareContentProtectionTeardownStatusEvent(HANDLE hEvent, DWORD* pdwCookie) override { return m_real3 ? m_real3->RegisterHardwareContentProtectionTeardownStatusEvent(hEvent, pdwCookie) : E_FAIL; }
    void STDMETHODCALLTYPE UnregisterHardwareContentProtectionTeardownStatus(DWORD dwCookie) override { if (m_real3) m_real3->UnregisterHardwareContentProtectionTeardownStatus(dwCookie); }

    // Hardware VRAM Governor: 6656 MB (6.5 GiB) safe ceiling for RTX 2070 Super Mobile 8GB
    // Preserves true CurrentUsage reporting so UE5 texture streaming properly manages mips
    HRESULT STDMETHODCALLTYPE QueryVideoMemoryInfo(
        UINT NodeIndex,
        DXGI_MEMORY_SEGMENT_GROUP MemorySegmentGroup,
        DXGI_QUERY_VIDEO_MEMORY_INFO* pVideoMemoryInfo) override
    {
        if (!m_real3) return E_FAIL;
        HRESULT hr = m_real3->QueryVideoMemoryInfo(NodeIndex, MemorySegmentGroup, pVideoMemoryInfo);
        if (SUCCEEDED(hr) && pVideoMemoryInfo != nullptr)
        {
            if (MemorySegmentGroup == DXGI_MEMORY_SEGMENT_GROUP_LOCAL)
            {
                const UINT64 VRAM_CEILING = 6144ULL * 1024ULL * 1024ULL; // 6.0 GiB honest ceiling
                if (pVideoMemoryInfo->Budget > VRAM_CEILING) {
                    pVideoMemoryInfo->Budget = VRAM_CEILING;
                }
                if (pVideoMemoryInfo->AvailableForReservation > pVideoMemoryInfo->Budget) {
                    pVideoMemoryInfo->AvailableForReservation = pVideoMemoryInfo->Budget;
                }
                static bool s_loggedBudget = false;
                if (!s_loggedBudget) {
                    LogArbiter("[SM75-Arbiter] QueryVideoMemoryInfo LOCAL: Enforced 6.0 GiB Ceiling (%llu MB Budget, %llu MB CurrentUsage)",
                               pVideoMemoryInfo->Budget / (1024ULL * 1024ULL),
                               pVideoMemoryInfo->CurrentUsage / (1024ULL * 1024ULL));
                    s_loggedBudget = true;
                }
            }
        }
        return hr;
    }

    HRESULT STDMETHODCALLTYPE SetVideoMemoryReservation(UINT NodeIndex, DXGI_MEMORY_SEGMENT_GROUP MemorySegmentGroup, UINT64 Reservation) override {
        return m_real3 ? m_real3->SetVideoMemoryReservation(NodeIndex, MemorySegmentGroup, Reservation) : E_FAIL;
    }
    HRESULT STDMETHODCALLTYPE RegisterVideoMemoryBudgetChangeNotificationEvent(HANDLE hEvent, DWORD* pdwCookie) override {
        return m_real3 ? m_real3->RegisterVideoMemoryBudgetChangeNotificationEvent(hEvent, pdwCookie) : E_FAIL;
    }
    void STDMETHODCALLTYPE UnregisterVideoMemoryBudgetChangeNotification(DWORD dwCookie) override {
        if (m_real3) m_real3->UnregisterVideoMemoryBudgetChangeNotification(dwCookie);
    }
    HRESULT STDMETHODCALLTYPE GetDesc3(DXGI_ADAPTER_DESC3* pDesc) override { return m_real4 ? m_real4->GetDesc3(pDesc) : E_FAIL; }
};

// ============================================================================
// ProxyDXGIFactory
// ============================================================================
class ProxyDXGIFactory : public IDXGIFactory6
{
private:
    std::atomic<ULONG> m_refCount{1};
    IDXGIFactory* m_real{nullptr};
    IDXGIFactory1* m_real1{nullptr};
    IDXGIFactory2* m_real2{nullptr};
    IDXGIFactory3* m_real3{nullptr};
    IDXGIFactory4* m_real4{nullptr};
    IDXGIFactory5* m_real5{nullptr};
    IDXGIFactory6* m_real6{nullptr};

public:
    ProxyDXGIFactory(IDXGIFactory* real) : m_real(real)
    {
        if (m_real) {
            m_real->QueryInterface(IID_PPV_ARGS(&m_real1));
            m_real->QueryInterface(IID_PPV_ARGS(&m_real2));
            m_real->QueryInterface(IID_PPV_ARGS(&m_real3));
            m_real->QueryInterface(IID_PPV_ARGS(&m_real4));
            m_real->QueryInterface(IID_PPV_ARGS(&m_real5));
            m_real->QueryInterface(IID_PPV_ARGS(&m_real6));
        }
    }

    virtual ~ProxyDXGIFactory()
    {
        if (m_real6) m_real6->Release();
        if (m_real5) m_real5->Release();
        if (m_real4) m_real4->Release();
        if (m_real3) m_real3->Release();
        if (m_real2) m_real2->Release();
        if (m_real1) m_real1->Release();
        if (m_real) m_real->Release();
    }

    HRESULT STDMETHODCALLTYPE QueryInterface(REFIID riid, void** ppvObject) override
    {
        if (!ppvObject) return E_POINTER;
        if (riid == __uuidof(IUnknown) ||
            riid == __uuidof(IDXGIObject) ||
            riid == __uuidof(IDXGIFactory) ||
            (riid == __uuidof(IDXGIFactory1) && m_real1) ||
            (riid == __uuidof(IDXGIFactory2) && m_real2) ||
            (riid == __uuidof(IDXGIFactory3) && m_real3) ||
            (riid == __uuidof(IDXGIFactory4) && m_real4) ||
            (riid == __uuidof(IDXGIFactory5) && m_real5) ||
            (riid == __uuidof(IDXGIFactory6) && m_real6))
        {
            AddRef();
            *ppvObject = this;
            return S_OK;
        }
        return m_real->QueryInterface(riid, ppvObject);
    }

    ULONG STDMETHODCALLTYPE AddRef() override { return ++m_refCount; }
    ULONG STDMETHODCALLTYPE Release() override {
        ULONG r = --m_refCount;
        if (r == 0) delete this;
        return r;
    }

    HRESULT STDMETHODCALLTYPE SetPrivateData(REFGUID Name, UINT DataSize, const void* pData) override { return m_real->SetPrivateData(Name, DataSize, pData); }
    HRESULT STDMETHODCALLTYPE SetPrivateDataInterface(REFGUID Name, const IUnknown* pUnknown) override { return m_real->SetPrivateDataInterface(Name, pUnknown); }
    HRESULT STDMETHODCALLTYPE GetPrivateData(REFGUID Name, UINT* pDataSize, void* pData) override { return m_real->GetPrivateData(Name, pDataSize, pData); }
    HRESULT STDMETHODCALLTYPE GetParent(REFIID riid, void** ppParent) override { return m_real->GetParent(riid, ppParent); }

    HRESULT STDMETHODCALLTYPE EnumAdapters(UINT Adapter, IDXGIAdapter** ppAdapter) override
    {
        if (!ppAdapter) return E_POINTER;
        IDXGIAdapter* realAdapter = nullptr;
        HRESULT hr = m_real->EnumAdapters(Adapter, &realAdapter);
        if (SUCCEEDED(hr) && realAdapter) {
            *ppAdapter = new ProxyDXGIAdapter(realAdapter, this);
            return S_OK;
        }
        return hr;
    }

    HRESULT STDMETHODCALLTYPE MakeWindowAssociation(HWND WindowHandle, UINT Flags) override { return m_real->MakeWindowAssociation(WindowHandle, Flags); }
    HRESULT STDMETHODCALLTYPE GetWindowAssociation(HWND* pWindowHandle) override { return m_real->GetWindowAssociation(pWindowHandle); }

    HRESULT STDMETHODCALLTYPE CreateSwapChain(IUnknown* pDevice, DXGI_SWAP_CHAIN_DESC* pDesc, IDXGISwapChain** ppSwapChain) override
    {
        if (!ppSwapChain) return E_POINTER;
        if (pDesc) {
            LogArbiter("[SM75-Arbiter] CreateSwapChain: %ux%u Format=%u BufferCount=%u Windowed=%d",
                       pDesc->BufferDesc.Width, pDesc->BufferDesc.Height, pDesc->BufferDesc.Format,
                       pDesc->BufferCount, pDesc->Windowed);
        }
        IDXGISwapChain* realSC = nullptr;
        HRESULT hr = m_real->CreateSwapChain(pDevice, pDesc, &realSC);
        if (SUCCEEDED(hr) && realSC) {
            *ppSwapChain = new ProxyDXGISwapChain(realSC, this);
            return S_OK;
        }
        if (FAILED(hr)) {
            LogArbiter("[SM75-Arbiter] CreateSwapChain FAILED: hr=0x%08lX", hr);
        }
        return hr;
    }

    HRESULT STDMETHODCALLTYPE CreateSoftwareAdapter(HMODULE Module, IDXGIAdapter** ppAdapter) override { return m_real->CreateSoftwareAdapter(Module, ppAdapter); }

    HRESULT STDMETHODCALLTYPE EnumAdapters1(UINT Adapter, IDXGIAdapter1** ppAdapter) override
    {
        if (!m_real1) return E_FAIL;
        if (!ppAdapter) return E_POINTER;
        IDXGIAdapter1* realAdapter = nullptr;
        HRESULT hr = m_real1->EnumAdapters1(Adapter, &realAdapter);
        if (SUCCEEDED(hr) && realAdapter) {
            *ppAdapter = (IDXGIAdapter1*)new ProxyDXGIAdapter(realAdapter, this);
            return S_OK;
        }
        return hr;
    }

    BOOL STDMETHODCALLTYPE IsCurrent() override { return m_real1 ? m_real1->IsCurrent() : TRUE; }
    BOOL STDMETHODCALLTYPE IsWindowedStereoEnabled() override { return m_real2 ? m_real2->IsWindowedStereoEnabled() : FALSE; }

    HRESULT STDMETHODCALLTYPE CreateSwapChainForHwnd(
        IUnknown* pDevice, HWND hWnd, const DXGI_SWAP_CHAIN_DESC1* pDesc,
        const DXGI_SWAP_CHAIN_FULLSCREEN_DESC* pFullscreenDesc, IDXGIOutput* pRestrictToOutput,
        IDXGISwapChain1** ppSwapChain) override
    {
        if (!m_real2) return E_FAIL;
        if (!ppSwapChain) return E_POINTER;
        if (pDesc) {
            LogArbiter("[SM75-Arbiter] CreateSwapChainForHwnd: %ux%u Format=%u BufferCount=%u Fullscreen=%d",
                       pDesc->Width, pDesc->Height, pDesc->Format, pDesc->BufferCount,
                       pFullscreenDesc ? (pFullscreenDesc->Windowed == FALSE) : 0);
        }
        IDXGISwapChain1* realSC = nullptr;
        HRESULT hr = m_real2->CreateSwapChainForHwnd(pDevice, hWnd, pDesc, pFullscreenDesc, pRestrictToOutput, &realSC);
        if (SUCCEEDED(hr) && realSC) {
            *ppSwapChain = (IDXGISwapChain1*)new ProxyDXGISwapChain(realSC, this);
            return S_OK;
        }
        if (FAILED(hr)) {
            LogArbiter("[SM75-Arbiter] CreateSwapChainForHwnd FAILED: hr=0x%08lX", hr);
        }
        return hr;
    }

    HRESULT STDMETHODCALLTYPE CreateSwapChainForCoreWindow(
        IUnknown* pDevice, IUnknown* pWindow, const DXGI_SWAP_CHAIN_DESC1* pDesc,
        IDXGIOutput* pRestrictToOutput, IDXGISwapChain1** ppSwapChain) override
    {
        if (!m_real2) return E_FAIL;
        if (!ppSwapChain) return E_POINTER;
        IDXGISwapChain1* realSC = nullptr;
        HRESULT hr = m_real2->CreateSwapChainForCoreWindow(pDevice, pWindow, pDesc, pRestrictToOutput, &realSC);
        if (SUCCEEDED(hr) && realSC) {
            *ppSwapChain = (IDXGISwapChain1*)new ProxyDXGISwapChain(realSC, this);
            return S_OK;
        }
        return hr;
    }

    HRESULT STDMETHODCALLTYPE GetSharedResourceAdapterLuid(HANDLE hResource, LUID* pLuid) override { return m_real2 ? m_real2->GetSharedResourceAdapterLuid(hResource, pLuid) : E_FAIL; }
    HRESULT STDMETHODCALLTYPE RegisterStereoStatusWindow(HWND WindowHandle, UINT wMsg, DWORD* pdwCookie) override { return m_real2 ? m_real2->RegisterStereoStatusWindow(WindowHandle, wMsg, pdwCookie) : E_FAIL; }
    HRESULT STDMETHODCALLTYPE RegisterStereoStatusEvent(HANDLE hEvent, DWORD* pdwCookie) override { return m_real2 ? m_real2->RegisterStereoStatusEvent(hEvent, pdwCookie) : E_FAIL; }
    void STDMETHODCALLTYPE UnregisterStereoStatus(DWORD dwCookie) override { if (m_real2) m_real2->UnregisterStereoStatus(dwCookie); }
    HRESULT STDMETHODCALLTYPE RegisterOcclusionStatusWindow(HWND WindowHandle, UINT wMsg, DWORD* pdwCookie) override { return m_real2 ? m_real2->RegisterOcclusionStatusWindow(WindowHandle, wMsg, pdwCookie) : E_FAIL; }
    HRESULT STDMETHODCALLTYPE RegisterOcclusionStatusEvent(HANDLE hEvent, DWORD* pdwCookie) override { return m_real2 ? m_real2->RegisterOcclusionStatusEvent(hEvent, pdwCookie) : E_FAIL; }
    void STDMETHODCALLTYPE UnregisterOcclusionStatus(DWORD dwCookie) override { if (m_real2) m_real2->UnregisterOcclusionStatus(dwCookie); }

    HRESULT STDMETHODCALLTYPE CreateSwapChainForComposition(
        IUnknown* pDevice, const DXGI_SWAP_CHAIN_DESC1* pDesc, IDXGIOutput* pRestrictToOutput,
        IDXGISwapChain1** ppSwapChain) override
    {
        if (!m_real2) return E_FAIL;
        if (!ppSwapChain) return E_POINTER;
        IDXGISwapChain1* realSC = nullptr;
        HRESULT hr = m_real2->CreateSwapChainForComposition(pDevice, pDesc, pRestrictToOutput, &realSC);
        if (SUCCEEDED(hr) && realSC) {
            *ppSwapChain = (IDXGISwapChain1*)new ProxyDXGISwapChain(realSC, this);
            return S_OK;
        }
        return hr;
    }

    UINT STDMETHODCALLTYPE GetCreationFlags() override { return m_real3 ? m_real3->GetCreationFlags() : 0; }

    HRESULT STDMETHODCALLTYPE EnumAdapterByLuid(LUID AdapterLuid, REFIID riid, void** ppvAdapter) override
    {
        if (!m_real4) return E_FAIL;
        if (!ppvAdapter) return E_POINTER;
        IDXGIAdapter* realAdapter = nullptr;
        HRESULT hr = m_real4->EnumAdapterByLuid(AdapterLuid, __uuidof(IDXGIAdapter), (void**)&realAdapter);
        if (SUCCEEDED(hr) && realAdapter) {
            ProxyDXGIAdapter* proxy = new ProxyDXGIAdapter(realAdapter, this);
            hr = proxy->QueryInterface(riid, ppvAdapter);
            proxy->Release(); // Balance the constructor refcount
            return hr;
        }
        return hr;
    }

    HRESULT STDMETHODCALLTYPE EnumWarpAdapter(REFIID riid, void** ppvAdapter) override { return m_real4 ? m_real4->EnumWarpAdapter(riid, ppvAdapter) : E_FAIL; }
    HRESULT STDMETHODCALLTYPE CheckFeatureSupport(DXGI_FEATURE Feature, void* pFeatureSupportData, UINT FeatureSupportDataSize) override {
        return m_real5 ? m_real5->CheckFeatureSupport(Feature, pFeatureSupportData, FeatureSupportDataSize) : E_FAIL;
    }

    HRESULT STDMETHODCALLTYPE EnumAdapterByGpuPreference(UINT Adapter, DXGI_GPU_PREFERENCE GpuPreference, REFIID riid, void** ppvAdapter) override
    {
        if (!m_real6) return E_FAIL;
        if (!ppvAdapter) return E_POINTER;
        IDXGIAdapter* realAdapter = nullptr;
        HRESULT hr = m_real6->EnumAdapterByGpuPreference(Adapter, GpuPreference, __uuidof(IDXGIAdapter), (void**)&realAdapter);
        if (SUCCEEDED(hr) && realAdapter) {
            ProxyDXGIAdapter* proxy = new ProxyDXGIAdapter(realAdapter, this);
            hr = proxy->QueryInterface(riid, ppvAdapter);
            proxy->Release(); // Balance constructor refcount
            return hr;
        }
        return hr;
    }
};

// Implementations of constructors and GetParent (no dangling raw parent pointers)
ProxyDXGISwapChain::ProxyDXGISwapChain(IDXGISwapChain* real, ProxyDXGIFactory*)
    : m_real(real)
{
    if (m_real) {
        m_real->QueryInterface(IID_PPV_ARGS(&m_real1));
        m_real->QueryInterface(IID_PPV_ARGS(&m_real2));
        m_real->QueryInterface(IID_PPV_ARGS(&m_real3));
        m_real->QueryInterface(IID_PPV_ARGS(&m_real4));
    }
}

ProxyDXGISwapChain::~ProxyDXGISwapChain()
{
    if (m_real4) m_real4->Release();
    if (m_real3) m_real3->Release();
    if (m_real2) m_real2->Release();
    if (m_real1) m_real1->Release();
    if (m_real) m_real->Release();
}

HRESULT STDMETHODCALLTYPE ProxyDXGISwapChain::GetParent(REFIID riid, void** ppParent)
{
    return m_real->GetParent(riid, ppParent);
}

ProxyDXGIAdapter::ProxyDXGIAdapter(IDXGIAdapter* real, ProxyDXGIFactory*)
    : m_real(real)
{
    if (m_real) {
        m_real->QueryInterface(IID_PPV_ARGS(&m_real1));
        m_real->QueryInterface(IID_PPV_ARGS(&m_real2));
        m_real->QueryInterface(IID_PPV_ARGS(&m_real3));
        m_real->QueryInterface(IID_PPV_ARGS(&m_real4));
    }
}

ProxyDXGIAdapter::~ProxyDXGIAdapter()
{
    if (m_real4) m_real4->Release();
    if (m_real3) m_real3->Release();
    if (m_real2) m_real2->Release();
    if (m_real1) m_real1->Release();
    if (m_real) m_real->Release();
}

HRESULT STDMETHODCALLTYPE ProxyDXGIAdapter::GetParent(REFIID riid, void** ppParent)
{
    return m_real->GetParent(riid, ppParent);
}

// ============================================================================
// Clean Native Exports & Tail-Call Trampolines (Zero Register Corruption)
// ============================================================================
extern "C" {

HRESULT WINAPI CreateDXGIFactory(REFIID riid, void** ppFactory)
{
    EnsureRealDxgiLoaded();
    if (!g_pfnCreateDXGIFactory || !ppFactory) return E_FAIL;
    IDXGIFactory* realFactory = nullptr;
    HRESULT hr = g_pfnCreateDXGIFactory(__uuidof(IDXGIFactory), (void**)&realFactory);
    if (SUCCEEDED(hr) && realFactory) {
        ProxyDXGIFactory* proxy = new ProxyDXGIFactory(realFactory);
        hr = proxy->QueryInterface(riid, ppFactory);
        proxy->Release(); // Balance constructor refcount
        return hr;
    }
    return hr;
}

HRESULT WINAPI CreateDXGIFactory1(REFIID riid, void** ppFactory)
{
    EnsureRealDxgiLoaded();
    if (!g_pfnCreateDXGIFactory1 || !ppFactory) return E_FAIL;
    IDXGIFactory1* realFactory = nullptr;
    HRESULT hr = g_pfnCreateDXGIFactory1(__uuidof(IDXGIFactory1), (void**)&realFactory);
    if (SUCCEEDED(hr) && realFactory) {
        ProxyDXGIFactory* proxy = new ProxyDXGIFactory(realFactory);
        hr = proxy->QueryInterface(riid, ppFactory);
        proxy->Release();
        return hr;
    }
    return hr;
}

HRESULT WINAPI CreateDXGIFactory2(UINT Flags, REFIID riid, void** ppFactory)
{
    EnsureRealDxgiLoaded();
    if (!g_pfnCreateDXGIFactory2 || !ppFactory) return E_FAIL;
    IDXGIFactory2* realFactory = nullptr;
    HRESULT hr = g_pfnCreateDXGIFactory2(Flags, __uuidof(IDXGIFactory2), (void**)&realFactory);
    if (SUCCEEDED(hr) && realFactory) {
        ProxyDXGIFactory* proxy = new ProxyDXGIFactory(realFactory);
        hr = proxy->QueryInterface(riid, ppFactory);
        proxy->Release();
        return hr;
    }
    return hr;
}

HRESULT WINAPI DXGIGetDebugInterface1(UINT Flags, REFIID riid, void** pDebug)
{
    EnsureRealDxgiLoaded();
    if (g_pfnDXGIGetDebugInterface1) return g_pfnDXGIGetDebugInterface1(Flags, riid, pDebug);
    return E_NOINTERFACE;
}

HRESULT WINAPI DXGIDeclareAdapterRemovalSupport()
{
    EnsureRealDxgiLoaded();
    if (g_pfnDXGIDeclareAdapterRemovalSupport) return g_pfnDXGIDeclareAdapterRemovalSupport();
    return S_OK;
}

// Ultra-fast tail-jump forwarding trampolines (1 machine instruction, ZERO register or stack clobbering)
#define JMP_EXPORT(name) \
    __attribute__((naked)) void name() { \
        asm volatile("jmp *pfn_" #name "(%rip)\n\t"); \
    }

JMP_EXPORT(ApplyCompatResolutionQuirking)
JMP_EXPORT(CompatString)
JMP_EXPORT(CompatValue)
JMP_EXPORT(DXGIDumpJournal)
JMP_EXPORT(PIXBeginCapture)
JMP_EXPORT(PIXEndCapture)
JMP_EXPORT(PIXGetCaptureState)
JMP_EXPORT(SetAppCompatStringPointer)
JMP_EXPORT(UpdateHMDEmulationStatus)
JMP_EXPORT(DXGID3D10CreateDevice)
JMP_EXPORT(DXGID3D10CreateLayeredDevice)
JMP_EXPORT(DXGID3D10GetLayeredDeviceSize)
JMP_EXPORT(DXGID3D10RegisterLayers)
JMP_EXPORT(DXGIDisableVBlankVirtualization)
JMP_EXPORT(DXGIReportAdapterConfiguration)

} // extern "C"

// ============================================================================
// DllMain
// ============================================================================
BOOL WINAPI DllMain(HINSTANCE hinstDLL, DWORD fdwReason, LPVOID)
{
    if (fdwReason == DLL_PROCESS_ATTACH) {
        g_selfModule = hinstDLL;
        DisableThreadLibraryCalls(hinstDLL);
        s_arbiterRunning.store(true, std::memory_order_relaxed);
        HANDLE hArbiter = CreateThread(nullptr, 0, ThreadArbiterRoutine, nullptr, 0, nullptr);
        if (hArbiter) CloseHandle(hArbiter);
    } else if (fdwReason == DLL_PROCESS_DETACH) {
        s_arbiterRunning.store(false, std::memory_order_relaxed);
    }
    return TRUE;
}
