#include "clang/CIR/FrontendAction/CIRCombineAction.h"
#include "mlir/Bytecode/BytecodeWriter.h"
#include "mlir/Dialect/DLTI/DLTI.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/OpenMP/OpenMPDialect.h"
#include "mlir/IR/BuiltinDialect.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/OwningOpRef.h"
#include "mlir/Parser/Parser.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassManager.h"
#include "clang/Basic/DiagnosticDriver.h"
#include "clang/Basic/DiagnosticFrontend.h"
#include "clang/CIR/Dialect/IR/CIRDialect.h"
#include "clang/CodeGen/BackendUtil.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Demangle/Demangle.h"
#include <optional>

using namespace cir;
using namespace mlir;
using namespace clang;

struct InferLaunchBoundsPass
    : public PassWrapper<InferLaunchBoundsPass,
                         OperationPass<ModuleOp>> {

  void runOnOperation() override {
    ModuleOp Module = getOperation();

    // Store kernel name to max threads per block mapping
    DenseMap<StringRef, int64_t> LaunchBounds;
    auto Container = *Module.getOps<cir::OffloadContainerOp>().begin();

    collectHostLaunches(Container.getHostModule().value(), LaunchBounds);
    annotateKernels(Container.getDeviceModule().value(), LaunchBounds);
  }

  // For every launch find out max threads per block for each kernel
  void collectHostLaunches(ModuleOp HostModule, DenseMap<StringRef, int64_t> &LaunchBounds) {
      for (auto F : HostModule.getOps<cir::FuncOp>()) {
        if (F.empty())
            continue;

        // Assume each __device_stub__* call follows a __cudaPushCallConfiguration call
        std::optional<int64_t> CurMaxThreads = std::nullopt;
        F.walk([&](cir::CallOp Call) {
            auto Callee = Call.getCallee();
            if (!Callee)
                return;

            std::string DemangledName = llvm::demangle(Callee.value());

            // Get BlockDim from __cudaPushCallConfiguration's operand
            if (DemangledName == "__cudaPushCallConfiguration") {
                Value BlockDimVal = Call.getOperand(1);

                auto MaxThreads = getMaxThreadsFromCudaPushCallConfig(BlockDimVal);
                if (MaxThreads.has_value()) {
                    CurMaxThreads = MaxThreads;
                } else {
                    CurMaxThreads = std::nullopt;
                }
            }

            // If CurMaxThreads has a value maintain max for each kernel
            if (StringRef(DemangledName).starts_with("__device_stub__")) {
                auto K = cast<cir::CUDAKernelNameAttr>(Call.getExtraAttrs().getElements().get("cu.kernel_name"));
                if (CurMaxThreads.has_value()) {
                    int64_t NewMaxThreads = CurMaxThreads.value();
                    CurMaxThreads = std::nullopt;
                    if (LaunchBounds.contains(K.getKernelName())) {
                        if (LaunchBounds[K.getKernelName()] != -1)
                            LaunchBounds[K.getKernelName()] = std::max(LaunchBounds[K.getKernelName()], NewMaxThreads);
                    } else {
                        LaunchBounds[K.getKernelName()] = NewMaxThreads;
                    }
                } else {
                    // For this launch, we can't determine max threads at compile time
                    // Don't annotate this kernel
                    LaunchBounds[K.getKernelName()] = -1;
                }
            }
        });
      }
  }

  // Set kernel's extra attribute "max_threads_per_block" to the value found by collectHostLaunches
  // Currently CUDA __launch_bounds__() is NYI in the incubator
  void annotateKernels(ModuleOp HostModule, DenseMap<StringRef, int64_t> &LaunchBounds) {
    for (auto F : HostModule.getOps<cir::FuncOp>()) {
        if (F.empty())
            continue;
        if (F.getCallingConv() != cir::CallingConv::PTXKernel)
            continue;
        if (!LaunchBounds.contains(F.getName()))
            continue;
        int64_t MaxThreadsPerBlock = LaunchBounds[F.getName()];
        if (MaxThreadsPerBlock == -1)
            continue;

        mlir::OpBuilder Builder(F.getContext());
        mlir::NamedAttrList NewAttrs(F.getExtraAttrs().getElements());
        NewAttrs.set("max_threads_per_block", Builder.getI64IntegerAttr(MaxThreadsPerBlock));
        F.setExtraAttrsAttr(
            cir::ExtraFuncAttributesAttr::get(
                F.getContext(),
                mlir::DictionaryAttr::get(F.getContext(), NewAttrs)));
    }
  }

  // Find dim3 constructor and get product of dimensions
  std::optional<int64_t> getMaxThreadsFromCudaPushCallConfig(Value Arg) {
    auto LoadOp = Arg.getDefiningOp<cir::LoadOp>();
    if (!LoadOp) return std::nullopt;

    Value Ptr = LoadOp.getAddr();

    std::optional<int64_t> MaxThreadsPerBlock;
    Ptr.getDefiningOp()->getBlock()->walk([&](cir::CallOp Dim3Call) {

        auto C = Dim3Call.getCallee();
        if (!C) return;

        if (!C.value().contains("dim3"))
            return;

        if (Dim3Call.getOperand(0) != Ptr)
            return;

        auto X = getConstantInt(Dim3Call->getOperand(1));
        auto Y = getConstantInt(Dim3Call->getOperand(2));
        auto Z = getConstantInt(Dim3Call->getOperand(3));

        if (X.has_value() && Y.has_value() && Z.has_value()) {
            MaxThreadsPerBlock = X.value() * Y.value() * Z.value();
        } else {
            MaxThreadsPerBlock = std::nullopt;
        }
    });

    return MaxThreadsPerBlock;
  }

  static std::optional<int64_t> getConstantInt(Value V) {
    // Get past casts
    while (auto Cast = V.getDefiningOp<cir::CastOp>())
        V = Cast.getSrc();

    // Return if constant
    if (auto C = V.getDefiningOp<cir::ConstantOp>())
        return C.getValueAttr<cir::IntAttr>().getSInt();

    return std::nullopt;
  }

  StringRef getArgument() const final {
    return "infer-launch-bounds";
  }

  StringRef getDescription() const final {
    return "Infer GPU launch bounds from host call sites";
  }
};

static mlir::FailureOr<mlir::OwningOpRef<mlir::ModuleOp>>
loadModule(llvm::MemoryBufferRef MbRef, mlir::MLIRContext &mlirContext) {
  auto Module =
      mlir::parseSourceString<mlir::ModuleOp>(MbRef.getBuffer(), &mlirContext);
  if (!Module)
    return mlir::failure();
  return Module;
}

CIRCombineAction::CIRCombineAction() : mlirContext(new mlir::MLIRContext) {}

void CIRCombineAction::ExecuteAction() {
  auto &Ci = getCompilerInstance();
  auto &Diags = Ci.getDiagnostics();
  const clang::FrontendOptions &Fo = Ci.getFrontendOpts();

  // Expect ParseFrontendArgs already validated these, but keep it defensive.
  if (Fo.CIRHostInput.empty() || Fo.CIRDeviceInput.empty()) {
    Diags.Report(clang::diag::err_fe_error_reading)
        << "missing -cir-host-input/-cir-device-input";
    return;
  }

  if (!Fo.EmitSplit && Fo.OutputFile.empty()) {
    Diags.Report(clang::diag::err_drv_missing_arg_mtp) << "-o";
    return;
  } else if (Fo.EmitSplit) {
    if (Fo.CIRHostOutput.empty() && Fo.CIRDeviceOutput.empty())
      Diags.Report(clang::diag::err_drv_missing_arg_mtp)
          << "-cir-host-output or -cir-device-output";
  }

  mlirContext->getOrLoadDialect<mlir::BuiltinDialect>();
  mlirContext->getOrLoadDialect<mlir::LLVM::LLVMDialect>();
  mlirContext->getOrLoadDialect<mlir::DLTIDialect>();
  mlirContext->getOrLoadDialect<cir::CIRDialect>();
  mlirContext->getOrLoadDialect<mlir::func::FuncDialect>();
  mlirContext->getOrLoadDialect<mlir::memref::MemRefDialect>();
  mlirContext->getOrLoadDialect<mlir::arith::ArithDialect>();
  mlirContext->getOrLoadDialect<mlir::omp::OpenMPDialect>();

  // Check for split mode, if both inputs are the same combined CIR file
  // This is a workaround for now, ideally split would have its own
  // FrontendAction
  bool isSplitMode = (Fo.CIRHostInput == Fo.CIRDeviceInput);

  if (isSplitMode) {
    llvm::ErrorOr<std::unique_ptr<llvm::MemoryBuffer>> CombinedInputOrErr =
        Ci.getFileManager().getBufferForFile(Fo.CIRHostInput);
    if (!CombinedInputOrErr) {
      std::error_code Ec = CombinedInputOrErr.getError();
      Diags.Report(clang::diag::err_fe_error_reading) << Fo.CIRHostInput;
      Diags.Report(clang::diag::note_drv_command_failed_diag_msg)
          << Ec.message();
      return;
    }

    auto CombinedModuleOr = loadModule(**CombinedInputOrErr, *mlirContext);
    if (mlir::failed(CombinedModuleOr)) {
      Diags.Report(clang::diag::err_fe_error_reading)
          << "failed to parse combined CIR module" << Fo.CIRHostInput;
      return;
    }
    mlir::OwningOpRef<mlir::ModuleOp> CombinedModule =
        std::move(*CombinedModuleOr);

    auto containers =
        llvm::to_vector(CombinedModule->getOps<cir::OffloadContainerOp>());
    if (containers.size() != 1) {
      Diags.Report(clang::diag::err_fe_error_reading)
          << "expected exactly one OffloadContainerOp in combined CIR";
      return;
    }
    cir::OffloadContainerOp Container = containers[0];

    auto EmitCIR = [&](mlir::ModuleOp &mOp, StringRef Output) {
      std::error_code EC;
      llvm::raw_fd_ostream OS(Output, EC, llvm::sys::fs::OF_None);

      if (EC) {
        Diags.Report(clang::diag::err_fe_error_opening)
            << Output << EC.message();
        return;
      }

      if (mlir::failed(mlir::writeBytecodeToFile(mOp.getOperation(), OS))) {
        Diags.Report(clang::diag::err_fe_error_backend) << Output;
        return;
      }
      OS.flush();
    };

    mlir::ModuleOp ExtractedModule;
    std::string TargetSymbol = !Fo.CIRDeviceOutput.empty() ? "device" : "host";

    for (auto &op : Container.getBody().front()) {
      if (auto modOp = mlir::dyn_cast<mlir::ModuleOp>(op)) {
        if (auto symName = modOp.getSymName()) {
          if (*symName == TargetSymbol) {
            ExtractedModule = modOp;
            break;
          }
        }
      }
    }

    if (!ExtractedModule) {
      Diags.Report(clang::diag::err_fe_error_reading)
          << "failed to find module '" << TargetSymbol << "' in combined CIR";
      return;
    }

    // Clone the module and remove the sym_name since standalone modules don't
    // need it
    auto ClonedModule = mlir::cast<mlir::ModuleOp>(ExtractedModule->clone());
    ClonedModule->removeAttr(mlir::SymbolTable::getSymbolAttrName());

    if (!Fo.CIRDeviceOutput.empty()) {
      EmitCIR(ClonedModule, Fo.CIRDeviceOutput);
    } else if (!Fo.CIRHostOutput.empty()) {
      EmitCIR(ClonedModule, Fo.CIRHostOutput);
    }

    ClonedModule.erase();
    return;
  }

  // Combine mode: load separate host and device CIR files and combine them
  llvm::ErrorOr<std::unique_ptr<llvm::MemoryBuffer>> HostInputOrErr =
      Ci.getFileManager().getBufferForFile(Fo.CIRHostInput);
  if (!HostInputOrErr) {
    std::error_code Ec = HostInputOrErr.getError();
    Diags.Report(clang::diag::err_fe_error_reading) << Fo.CIRHostInput;
    Diags.Report(clang::diag::note_drv_command_failed_diag_msg) << Ec.message();
    return;
  }

  llvm::ErrorOr<std::unique_ptr<llvm::MemoryBuffer>> DeviceInputOrErr =
      Ci.getFileManager().getBufferForFile(Fo.CIRDeviceInput);
  if (!DeviceInputOrErr) {
    std::error_code Ec = DeviceInputOrErr.getError();
    Diags.Report(clang::diag::err_fe_error_reading) << Fo.CIRDeviceInput;
    Diags.Report(clang::diag::note_drv_command_failed_diag_msg) << Ec.message();
    return;
  }

  std::unique_ptr<llvm::MemoryBuffer> HostInput = std::move(*HostInputOrErr);
  std::unique_ptr<llvm::MemoryBuffer> DeviceInput =
      std::move(*DeviceInputOrErr);

  auto HostCirModuleOr = loadModule(*HostInput, *mlirContext);
  if (mlir::failed(HostCirModuleOr)) {
    Diags.Report(clang::diag::err_fe_error_reading)
        << "failed to parse CIR module" << Fo.CIRHostInput;
    return;
  }
  mlir::OwningOpRef<mlir::ModuleOp> HostCirModule = std::move(*HostCirModuleOr);

  auto DeviceCirModuleOr = loadModule(*DeviceInput, *mlirContext);
  if (mlir::failed(DeviceCirModuleOr)) {
    Diags.Report(clang::diag::err_fe_error_reading)
        << "failed to parse CIR module" << Fo.CIRDeviceInput;
    return;
  }
  mlir::OwningOpRef<mlir::ModuleOp> DeviceCirModule =
      std::move(*DeviceCirModuleOr);

  // Rename nested modules so the container verifier can find them.
  HostCirModule->setSymNameAttr(mlir::StringAttr::get(mlirContext, "host"));
  DeviceCirModule->setSymNameAttr(mlir::StringAttr::get(mlirContext, "device"));

  // Create a new top-level module which will hold the container.
  auto Loc = mlir::UnknownLoc::get(mlirContext);
  mlir::ModuleOp Combined = mlir::ModuleOp::create(Loc);

  mlir::OpBuilder Builder = mlir::OpBuilder::atBlockBegin(Combined.getBody());
  // Insert the container op into the top-level module body.
  Builder.setInsertionPointToStart(Combined.getBody());
  auto Container = cir::OffloadContainerOp::create(Builder, Loc);

  // Ensure the container region has a block.
  mlir::Region &Body = Container.getBody();
  if (Body.empty())
    Body.push_back(new mlir::Block());

  mlir::Block &Blk = Body.front();
  mlir::OpBuilder IB(&Blk, Blk.end());

  // Clone the parsed host/device modules into the container body.
  // (Cloning is simplest/robust for PR2.)
  IB.insert(HostCirModule->getOperation()->clone());
  IB.insert(DeviceCirModule->getOperation()->clone());

  // Perform launch bounds inference
  mlir::PassManager pm(mlirContext);
  pm.addPass(std::make_unique<InferLaunchBoundsPass>());

  if (failed(pm.run(Combined))) {
    Diags.Report(clang::diag::err_fe_error_backend)
        << "InferLaunchBoundsPass pass failed for combined CIR module";
  }

  auto EmitCIR = [&](mlir::ModuleOp &mOp, StringRef Output) {
    std::error_code EC;
    llvm::raw_fd_ostream OS(Output, EC, llvm::sys::fs::OF_None);

    if (EC) {
      Diags.Report(clang::diag::err_fe_error_opening) << Output << EC.message();
      return;
    }

    if (mlir::failed(mlir::writeBytecodeToFile(mOp.getOperation(), OS))) {
      Diags.Report(clang::diag::err_fe_error_backend) << Output;
      return;
    }
    OS.flush();
  };

  if (!Fo.EmitSplit) {
    EmitCIR(Combined, Fo.OutputFile);
    return;
  }

  // split mode
  bool outputHost = !Fo.CIRHostOutput.empty();
  bool outputDevice = !Fo.CIRDeviceOutput.empty();

  if (outputDevice) {
    auto devModOr = Container.getDeviceModule();
    if (!devModOr)
      Container.emitError("missing device module in offload container");
    else
      EmitCIR(*devModOr, Fo.CIRDeviceOutput);
  }

  if (outputHost) {
    auto hostModOr = Container.getHostModule();
    if (!hostModOr)
      Container.emitError("missing host module in offload container");
    else
      EmitCIR(*hostModOr, Fo.CIRHostOutput);
  }
}
