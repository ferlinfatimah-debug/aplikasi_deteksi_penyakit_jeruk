import 'package:file_picker/file_picker.dart';
import 'package:flutter/material.dart';
import 'package:permission_handler/permission_handler.dart';
import 'package:shared_preferences/shared_preferences.dart';
import 'package:webview_flutter/webview_flutter.dart';
import 'package:webview_flutter_android/webview_flutter_android.dart';

void main() {
  runApp(const CitraCareApp());
}

class CitraCareApp extends StatelessWidget {
  const CitraCareApp({super.key});

  @override
  Widget build(BuildContext context) {
    return MaterialApp(
      title: 'CitraCare',
      debugShowCheckedModeBanner: false,
      theme: ThemeData(
        colorScheme: ColorScheme.fromSeed(
          seedColor: const Color(0xFF16845B),
          brightness: Brightness.light,
        ),
        useMaterial3: true,
      ),
      home: const CitraCareHome(),
    );
  }
}

class CitraCareHome extends StatefulWidget {
  const CitraCareHome({super.key});

  @override
  State<CitraCareHome> createState() => _CitraCareHomeState();
}

class _CitraCareHomeState extends State<CitraCareHome> {
  static const _urlKey = 'citracare_site_url';
  final _urlController = TextEditingController();
  late final WebViewController _webViewController;
  String? _siteUrl;
  String? _loadError;
  bool _isLoading = false;
  bool _isStarting = true;
  bool _canGoBack = false;
  int _progress = 0;

  @override
  void initState() {
    super.initState();
    _loadSavedUrl();
  }

  void _initializeWebView() {
    if (_isWebViewInitialized) return;
    _isWebViewInitialized = true;
    _webViewController = WebViewController()
      ..setJavaScriptMode(JavaScriptMode.unrestricted)
      ..setNavigationDelegate(
        NavigationDelegate(
          onPageStarted: (_) {
            if (!mounted) return;
            setState(() {
              _isLoading = true;
              _loadError = null;
            });
          },
          onProgress: (progress) {
            if (mounted) setState(() => _progress = progress);
          },
          onPageFinished: (_) async {
            final canGoBack = await _webViewController.canGoBack();
            if (!mounted) return;
            setState(() {
              _isLoading = false;
              _canGoBack = canGoBack;
            });
          },
          onWebResourceError: (error) {
            if (error.isForMainFrame != false && mounted) {
              setState(() {
                _isLoading = false;
                _loadError =
                    'Halaman gagal dimuat. Periksa koneksi internet dan URL hosting.';
              });
            }
          },
          onNavigationRequest: (request) {
            final uri = Uri.tryParse(request.url);
            if (uri != null && uri.scheme == 'https') {
              return NavigationDecision.navigate;
            }
            return NavigationDecision.prevent;
          },
        ),
      );
    _configureAndroidWebView();
  }

  bool _isWebViewInitialized = false;

  Future<void> _configureAndroidWebView() async {
    final platformController = _webViewController.platform;
    if (platformController is! AndroidWebViewController) return;

    await platformController.setOnShowFileSelector((_) async {
      try {
        final selection = await FilePicker.pickFiles(
          type: FileType.image,
          dialogTitle: 'Pilih foto daun jeruk',
        );
        return selection
                .where((file) => file.path != null)
                .map((file) => Uri.file(file.path!).toString())
                .toList();
      } catch (error) {
        _showMessage('Gagal membuka foto: $error');
        return <String>[];
      }
    });

    await platformController.setOnPlatformPermissionRequest((request) async {
      if (request.types.length == 1 &&
          request.types.contains(WebViewPermissionResourceType.camera)) {
        final status = await Permission.camera.request();
        if (status.isGranted) {
          await request.grant();
          return;
        }
      }
      await request.deny();
    });
  }

  Future<void> _loadSavedUrl() async {
    final preferences = await SharedPreferences.getInstance();
    final savedUrl = preferences.getString(_urlKey);
    if (!mounted) return;
    if (savedUrl != null && _httpsUri(savedUrl) != null) {
      _initializeWebView();
      _urlController.text = savedUrl;
      setState(() {
        _siteUrl = savedUrl;
        _isLoading = true;
        _isStarting = false;
      });
      await _webViewController.loadRequest(Uri.parse(savedUrl));
      return;
    }
    setState(() => _isStarting = false);
  }

  Uri? _httpsUri(String value) {
    final uri = Uri.tryParse(value.trim());
    if (uri == null ||
        uri.scheme.toLowerCase() != 'https' ||
        uri.host.isEmpty ||
        uri.userInfo.isNotEmpty) {
      return null;
    }
    return uri;
  }

  Future<void> _connectToSite() async {
    final uri = _httpsUri(_urlController.text);
    if (uri == null) {
      _showMessage('Masukkan URL hosting yang valid dan diawali https://.');
      return;
    }

    final normalizedUrl = uri.toString();
    final preferences = await SharedPreferences.getInstance();
    await preferences.setString(_urlKey, normalizedUrl);
    if (!mounted) return;
    _initializeWebView();
    setState(() {
      _siteUrl = normalizedUrl;
      _loadError = null;
      _isLoading = true;
      _progress = 0;
    });
    await _webViewController.loadRequest(uri);
  }

  Future<void> _editSiteUrl() async {
    _urlController.text = _siteUrl ?? '';
    await showModalBottomSheet<void>(
      context: context,
      isScrollControlled: true,
      showDragHandle: true,
      builder: (context) => Padding(
        padding: EdgeInsets.fromLTRB(
          24,
          8,
          24,
          MediaQuery.viewInsetsOf(context).bottom + 24,
        ),
        child: Column(
          mainAxisSize: MainAxisSize.min,
          crossAxisAlignment: CrossAxisAlignment.stretch,
          children: [
            Text('Alamat aplikasi', style: Theme.of(context).textTheme.titleLarge),
            const SizedBox(height: 12),
            TextField(
              controller: _urlController,
              keyboardType: TextInputType.url,
              textInputAction: TextInputAction.go,
              onSubmitted: (_) {
                Navigator.pop(context);
                _connectToSite();
              },
              decoration: const InputDecoration(
                labelText: 'URL hosting HTTPS',
                hintText: 'https://nama-aplikasi.streamlit.app',
                border: OutlineInputBorder(),
              ),
            ),
            const SizedBox(height: 16),
            FilledButton.icon(
              onPressed: () {
                Navigator.pop(context);
                _connectToSite();
              },
              icon: const Icon(Icons.link),
              label: const Text('Simpan dan buka'),
            ),
          ],
        ),
      ),
    );
  }

  Future<void> _refresh() async {
    setState(() {
      _loadError = null;
      _isLoading = true;
    });
    await _webViewController.reload();
  }

  void _showMessage(String message) {
    if (!mounted) return;
    ScaffoldMessenger.of(context)
      ..hideCurrentSnackBar()
      ..showSnackBar(SnackBar(content: Text(message)));
  }

  @override
  void dispose() {
    _urlController.dispose();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    return PopScope(
      canPop: !_canGoBack,
      onPopInvokedWithResult: (didPop, _) async {
        if (!didPop && _canGoBack) {
          await _webViewController.goBack();
          final canGoBack = await _webViewController.canGoBack();
          if (mounted) setState(() => _canGoBack = canGoBack);
        }
      },
      child: Scaffold(
        appBar: AppBar(
          title: const Text(
            'CitraCare',
            style: TextStyle(fontWeight: FontWeight.w700),
          ),
          actions: [
            if (_siteUrl != null)
              IconButton(
                tooltip: 'Muat ulang',
                onPressed: _refresh,
                icon: const Icon(Icons.refresh),
              ),
            IconButton(
              tooltip: 'Pengaturan alamat',
              onPressed: _editSiteUrl,
              icon: const Icon(Icons.settings_outlined),
            ),
          ],
        ),
        body: _isStarting
            ? const Center(child: CircularProgressIndicator())
            : _siteUrl == null
            ? _buildSetupPage()
            : _buildWebView(),
      ),
    );
  }

  Widget _buildSetupPage() {
    return Center(
      child: SingleChildScrollView(
        padding: const EdgeInsets.all(24),
        child: ConstrainedBox(
          constraints: const BoxConstraints(maxWidth: 480),
          child: Column(
            crossAxisAlignment: CrossAxisAlignment.stretch,
            children: [
              const Icon(
                Icons.eco_outlined,
                size: 72,
                color: Color(0xFF16845B),
              ),
              const SizedBox(height: 16),
              Text(
                'Deteksi penyakit jeruk',
                textAlign: TextAlign.center,
                style: Theme.of(context).textTheme.headlineSmall?.copyWith(
                  fontWeight: FontWeight.bold,
                ),
              ),
              const SizedBox(height: 8),
              Text(
                'Hubungkan aplikasi ke alamat hosting CitraCare Anda untuk mulai memeriksa foto daun.',
                textAlign: TextAlign.center,
                style: Theme.of(context).textTheme.bodyLarge,
              ),
              const SizedBox(height: 24),
              TextField(
                controller: _urlController,
                keyboardType: TextInputType.url,
                textInputAction: TextInputAction.go,
                onSubmitted: (_) => _connectToSite(),
                decoration: const InputDecoration(
                  labelText: 'URL hosting HTTPS',
                  hintText: 'https://nama-aplikasi.streamlit.app',
                  prefixIcon: Icon(Icons.language),
                  border: OutlineInputBorder(),
                ),
              ),
              const SizedBox(height: 16),
              FilledButton.icon(
                onPressed: _connectToSite,
                icon: const Icon(Icons.open_in_browser),
                label: const Text('Hubungkan'),
              ),
              const SizedBox(height: 12),
              Text(
                'URL publik HTTPS diperlukan. Setelah tersimpan, alamat akan '
                'digunakan otomatis saat aplikasi dibuka kembali.',
                textAlign: TextAlign.center,
                style: Theme.of(context).textTheme.bodySmall,
              ),
            ],
          ),
        ),
      ),
    );
  }

  Widget _buildWebView() {
    return Stack(
      children: [
        WebViewWidget(controller: _webViewController),
        if (_isLoading)
          Align(
            alignment: Alignment.topCenter,
            child: LinearProgressIndicator(
              value: _progress == 0 ? null : _progress / 100,
            ),
          ),
        if (_loadError != null)
          Align(
            alignment: Alignment.topCenter,
            child: Material(
              color: Theme.of(context).colorScheme.errorContainer,
              child: Padding(
                padding: const EdgeInsets.all(12),
                child: Row(
                  children: [
                    Expanded(child: Text(_loadError!)),
                    TextButton(onPressed: _refresh, child: const Text('Ulangi')),
                  ],
                ),
              ),
            ),
          ),
      ],
    );
  }
}
