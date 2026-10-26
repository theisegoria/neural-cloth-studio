# Contributing

Thanks for helping! Bug reports, garments that import badly and pull requests are all welcome.

- **Build**: open `Neural Cloth Studio.xcodeproj` in Xcode 27 on Apple silicon with macOS 27, or run
  `Scripts/make-app.sh`. After adding files, run `xcodegen generate`; the checked-in project is generated from
  `project.yml`.
- **Test**: `swift test` runs the library tests (glTF round trips, energies, model format). The Xcode scheme's tests add a
  UI screenshot tour.
- **Style**: Swift 6 language mode, no third-party dependencies, and comments that say why rather than what. Match
  the surrounding code.
- **Import problems**: attach the `.glb`, or a cut-down one, and the import notes the app showed.

By contributing you agree that your work is released under the MIT licence.
