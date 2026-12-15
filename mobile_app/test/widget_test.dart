import 'package:citracare_mobile/main.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:shared_preferences/shared_preferences.dart';

void main() {
  testWidgets('shows HTTPS setup when no hosted URL is saved', (tester) async {
    SharedPreferences.setMockInitialValues({});
    await tester.pumpWidget(const CitraCareApp());
    await tester.pumpAndSettle();

    expect(find.text('Deteksi penyakit jeruk'), findsOneWidget);
    expect(find.text('Hubungkan'), findsOneWidget);
    expect(find.text('URL hosting HTTPS'), findsOneWidget);
  });
}
