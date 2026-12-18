# About

nanoclo is an external type checker for the [Lean 4](https://lean-lang.org/) programming language and theorem prover, forked from [nanoda_lib](https://github.com/ammkrn/nanoda_lib). You can read more about what an external type checker is and why you might want to use one in [this book](https://ammkrn.github.io/type_checking_in_lean4/).

Terms in flight are closures: an expression paired with an interned environment. Entering a binder extends the environment in O(1), a variable occurrence reads its entry through skew-binary jump pointers in O(log i), and substitution into a body happens only when a type crosses back out of the checker. On a spine of n binders whose variables are read far below them, checking costs O(n) where substituting into the body at each binder costs O(n²); the `beta-ladder` and `let-ladder` tests in the [Lean Kernel Arena](https://github.com/leanprover/lean-kernel-arena) measure exactly this.

Inference remembers the type of a term against the bindings that term reads, rather than against the whole environment it stood in. A subterm the proof reaches along many branches then asks one question whenever those branches agree on the bindings it names, whatever else they bind: checking `CategoryTheory.Limits.colimitLimitToLimitColimit_surjective` reaches one such subterm under 543 binder telescopes that differ only outside it, and infers it once rather than 543 times.

Conversion evaluates both sides into a graph of interned values, unified by one match per pair: a value names its construction, so two equal terms reached twice compare as integers, an argument evaluates at most once through its thunk, and a constant unfolds at most once per instantiation. A delayed argument is named by the bindings it reads rather than by the environment it sits in, so `f x` reached under two environments that agree on `f` and `x` is one thunk however the rest of those environments differ, and the two occurrences evaluate once between them. Each top-level conversion races three strategies: one compares the arguments of two applications of one constant before unfolding it, one unfolds at once, and one races the two choices at every such pair, as in Courant and Leroy's concurrent convertibility checker. The three run as coroutines on stacks of their own, so none loses work when it yields, and the first answer wins. Unfolding first can miss an equality that comparing the arguments finds, so a no from the strategy that unfolds at once only removes it from the race, and the racing strategy answers no for a pair only when both of its choices fail. One attempt runs alone until it meets two applications of one constant, the first pair where the strategies differ; there the other two start from a copy of the pending comparisons. From then on, for every step of the strategy that unfolds at once, the strategy that compares arguments takes seven and the racing strategy a quarter, so a conversion costs at most 1.18 times the first strategy, 8.3 times the second when it answers yes, or 33 times the third, plus a slice.

The value representation, the conversion algorithm, and the fast path of the export parser come from [sokonanoda](https://github.com/intgrah/sokonanoda) (Apache-2.0), whose normalisation by evaluation follows [smalltt](https://github.com/AndrasKovacs/smalltt). The closure machinery above is nanoclo's own.

# Usage

## Building and running the binary

Either run the binary directly through cargo `cargo run --release -- <path_to_config>`, or build the binary using `cargo build --release`, then run the built binary, passing a path to a [configuration](#configuration-file). Building with cargo should just work on all modern platforms without requiring additional build steps.

The binary takes a single argument, which is a path to a json configuration file describing the resource locations and desired options needed to run the type checker. Export files can be streamed via stdin rather than by file path by setting the configuration option `use_stdin: true`, at which point the executable will expect to receive the contents of the export file via stdin.

Export files can be created with [lean4export](https://github.com/leanprover/lean4export).

## Using the library

The library component can be imported and used as a normal rust crate by specifying it as a dependency in a `Cargo.toml` file.

# Configuration file

The execution conditions of `nanoclo` are determined by a json configuration file, there is no old school CLI. This was a conscious design choice to accommodate modern development practices (checking in to version control, use with CI and automation) and what we envision to be the most likely use case for external type checkers (running a suite of external checkers). The UI for external checkers is somewhat TBD and is expected to evolve as the community starts to integrate these into what they're doing.

Given that lean4export already uses json as its export format, adding a json parser as a dependency doesn't increase the overall complexity of the project.

## Configuration options

Users can either specify a path to the export file to be checked, or set `"use_stdin": true`, in which case the program will wait for the export file to be passed via stdin. If the `"export_file_path"` key is not defined, then `"use_stdin"` must be set to `true`. Specifying an export file and setting `"use_stdin": true` are mutually exclusive, and will result in a hard error.

The `"permitted_axioms"` list is where users specify the axioms an export file is permitted to use. For axioms to be permitted, they must be identified in the config file. The average Lean user will want to permit the three semi-official axioms, which are `Quot.sound`, `Classical.choice`, and `propext`, and most export files will also rely on `Lean.trustCompiler`.

if `"unpermitted_axiom_hard_error"` is set to `true`, the presence of an axiom in the export file that is not in the `permitted_axioms` list will cause a hard error and abort checking, regardless of whether it's used by any later declarations. If set to `false`, the unpermitted axiom will simply be ignored, meaning it will not be checked, will not be added to the environment, and will cause a hard error only if another exported declaration actually tries to use it. This value is currently set to `true` by default out of an abundance of caution, but this may change; most users will probably want to set this to `false`, since things like the prelude's `sorryAx` are declared so that they may be used by metaprograms, but will not actually be invoked by other declarations in the file and are therefore safe to just skip.

If `"unsafe_permit_all_axioms"` is set to `true`, all axioms will be admitted to the environment (when using this option, you must also explicitly set `"unpermitted_axiom_hard_error": false` to avoid a hard error on startup). This is checked so as to be mutually exclusive with any of the axiom allow list/whitelist features: it cannot be combined with `"unpermitted_axiom_hard_error": true` or with a non-empty `"permitted_axioms"` list, and either combination will result in a hard error. Defaults to `false`.

`"nat_extension"` and `"string_extension"` enable or disable the Nat and String kernel extensions. While we expect most users to opt into the Nat and String kernel extensions, they are disabled by default.

`"pp_declars"` is a list of declarations to be printed back by the pretty printer.

`"pp_options"` are the options to be used by the pretty printer.

`"pp_to_stdout"` determines whether the pretty printer output is written to stdout. This is not mutually exclusive with `"pp_output_path"`; if both options are set, the pretty printer output will be written to both stdout and the specified path.

`"pp_output_path"` can be set if the pretty printer output should be written to a file path. This is not mutually exclusive with `"pp_output_path"`; if both options are set, the pretty printer output will be written to both stdout and the specified path.

`"declar_sep"` is a separator to print between each pretty printed declaration. A default of "\n\n" will end each declaration with a newline, then put a blank line between successive declarations. While this does allow for the injection of arbitrary strings into the pretty printer output, it's rejected if not valid UTF-8, and the configuration file is controlled entirely by the operator of the type checker, so I don't consider this any more of a vector for attack than specifying an incorrect export file path or knowingly whitelisting an unsound axiom.

If `"print_success_message"` is set to false, no additional output will be printed on success, and users should look to the platform-specific exit code. If `"pp_to_stdout"` is `true` and `"print_success_message"` is `false` the pretty printer output will still be written to stdout.

An example configuration file:

```
{
    "export_file_path": "MyLeanProject/export",
    "use_stdin": false,
    "permitted_axioms": [
        "propext",
        "Classical.choice",
        "Quot.sound",
        "Lean.trustCompiler"
    ],
    "unpermitted_axiom_hard_error": true,
    "nat_extension": true,
    "string_extension": true,
    "pp_declars": ["Nat.add_zero", "Eq.symm"],
    "pp_output_path": "/Users/user/file.txt",
    "pp_to_stdout": false,
    "pp_options": {
        "all": null,
        "explicit": false,
        "universes": null,
        "notation": null,
        "proofs": false,
        "indent": 2,
        "width": 100,
        "declar_sep": "\n\n",
    },
    "print_success_message": false
}
```
