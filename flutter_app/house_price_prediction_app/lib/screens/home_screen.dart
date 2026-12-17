import 'package:flutter/material.dart';
import 'package:get/get.dart';

import '../config/app_routes.dart';
import '../controllers/home_controller.dart';

class HomeScreen extends GetView<HomeController> {
  const HomeScreen({super.key});

  Future<void> _testConnection(BuildContext context) async {
    final messenger = ScaffoldMessenger.of(context);
    final message = await controller.testConnection();
    if (!context.mounted) return;
    messenger
      ..hideCurrentSnackBar()
      ..showSnackBar(SnackBar(content: Text(message)));
  }

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    final scheme = theme.colorScheme;

    return Scaffold(
      body: SafeArea(
        child: ListView(
          padding: const EdgeInsets.all(20),
          children: [
            Container(
              padding: const EdgeInsets.fromLTRB(24, 32, 24, 28),
              decoration: BoxDecoration(
                borderRadius: BorderRadius.circular(28),
                gradient: LinearGradient(
                  begin: Alignment.topLeft,
                  end: Alignment.bottomRight,
                  colors: [scheme.primary, const Color(0xFF083D2D)],
                ),
              ),
              child: Column(
                children: [
                  Image.asset(
                    'assets/icon/app_icon_foreground.png',
                    height: 150,
                  ),
                  const SizedBox(height: 20),
                  Text(
                    'GharKiKeemat',
                    textAlign: TextAlign.center,
                    style: theme.textTheme.headlineSmall?.copyWith(
                      color: Colors.white,
                      fontWeight: FontWeight.bold,
                    ),
                  ),
                  const SizedBox(height: 8),
                  Text(
                    'Estimate property prices across Pakistan.',
                    textAlign: TextAlign.center,
                    style: theme.textTheme.bodyLarge?.copyWith(
                      color: Colors.white70,
                    ),
                  ),
                ],
              ),
            ),
            const SizedBox(height: 24),
            FilledButton.icon(
              onPressed: () => Get.toNamed<void>(AppRoutes.form),
              icon: const Icon(Icons.calculate_outlined),
              label: const Text('Predict Property Price'),
            ),
            const SizedBox(height: 28),
            Text('How it works', style: theme.textTheme.titleMedium),
            const SizedBox(height: 8),
            const _Step(
              Icons.edit_note,
              'Enter details',
              'Type, city, location, rooms and area.',
            ),
            const _Step(
              Icons.insights,
              'Model estimates',
              'A machine learning model trained on property listings.',
            ),
            const _Step(
              Icons.payments_outlined,
              'See the price',
              'Shown in rupees, Crore and Lakh.',
            ),
            const SizedBox(height: 8),
            Obx(() {
              final checking = controller.isChecking.value;
              return TextButton.icon(
                onPressed: checking ? null : () => _testConnection(context),
                icon: const Icon(Icons.wifi_tethering),
                label: Text(
                  checking ? 'Checking...' : 'Test server connection',
                ),
              );
            }),
          ],
        ),
      ),
    );
  }
}

class _Step extends StatelessWidget {
  const _Step(this.icon, this.title, this.text);

  final IconData icon;
  final String title;
  final String text;

  @override
  Widget build(BuildContext context) {
    return Card.outlined(
      child: ListTile(
        leading: CircleAvatar(child: Icon(icon)),
        title: Text(title),
        subtitle: Text(text),
      ),
    );
  }
}