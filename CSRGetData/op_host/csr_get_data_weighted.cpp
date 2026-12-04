/* -------------------------------------------------------------------------
 * CSRGetDataWeighted host side: op definition, InferShape/InferDataType and
 * tiling.
 *
 * DGL reference:
 *   template <typename DType>
 *   runtime::NDArray CSRGetData(CSRMatrix, NDArray rows, NDArray cols,
 *                               NDArray weights, DType filler)
 *
 * Registered-op I/O (see README.md):
 *   required inputs : indptr, indices, rows, cols, weights (float32)
 *   optional input  : data        (when absent, the stored position is used)
 *   attr            : filler (float, default -1.0)
 *   output          : out (float32), shape [max(rows_len, cols_len)]
 * ------------------------------------------------------------------------- */
#include "../op_kernel/csr_get_data_weighted_tiling.h"

#include <algorithm>
#include <cstdint>

#include "op_common/log/log.h"
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"

namespace {
constexpr size_t kInIndptr = 0;
constexpr size_t kInIndices = 1;
constexpr size_t kInRows = 2;
constexpr size_t kInCols = 3;
constexpr size_t kInWeights = 4;
constexpr size_t kInData = 5;

constexpr uint32_t kIdTypeInt32 = 0;
constexpr uint32_t kIdTypeInt64 = 1;

ge::graphStatus Get1DInputLen(gert::TilingContext* context, size_t index, const char* name, int64_t* len) {
    const gert::StorageShape* shape = context->GetInputShape(index);
    if (shape == nullptr) {
        OP_LOGE(context->GetNodeName(), "input %s is missing", name);
        return ge::GRAPH_FAILED;
    }
    const gert::Shape& storageShape = shape->GetStorageShape();
    if (storageShape.GetDimNum() != 1) {
        OP_LOGE(context->GetNodeName(), "input %s must be 1-D, got rank %zu", name, storageShape.GetDimNum());
        return ge::GRAPH_FAILED;
    }
    *len = storageShape.GetDim(0);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus GetInputDtype(gert::TilingContext* context, size_t index, const char* name, ge::DataType* dtype) {
    const auto* desc = context->GetInputDesc(index);
    if (desc == nullptr) {
        OP_LOGE(context->GetNodeName(), "input %s desc is missing", name);
        return ge::GRAPH_FAILED;
    }
    *dtype = desc->GetDataType();
    return ge::GRAPH_SUCCESS;
}
}  // namespace

namespace optiling {
static ge::graphStatus TilingFunc(gert::TilingContext* context) {
    CSRGetDataWeightedTilingData* tiling = context->GetTilingData<CSRGetDataWeightedTilingData>();

    int64_t indptrLen = 0;
    int64_t nnz = 0;
    int64_t rowLen = 0;
    int64_t colLen = 0;
    int64_t weightsLen = 0;
    if (Get1DInputLen(context, kInIndptr, "indptr", &indptrLen) != ge::GRAPH_SUCCESS ||
        Get1DInputLen(context, kInIndices, "indices", &nnz) != ge::GRAPH_SUCCESS ||
        Get1DInputLen(context, kInRows, "rows", &rowLen) != ge::GRAPH_SUCCESS ||
        Get1DInputLen(context, kInCols, "cols", &colLen) != ge::GRAPH_SUCCESS ||
        Get1DInputLen(context, kInWeights, "weights", &weightsLen) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    if (indptrLen < 1) {
        OP_LOGE(context->GetNodeName(), "indptr must contain at least one element");
        return ge::GRAPH_FAILED;
    }
    if (!(rowLen == colLen || rowLen == 1 || colLen == 1)) {
        OP_LOGE(context->GetNodeName(), "rows/cols length mismatch: %ld vs %ld", rowLen, colLen);
        return ge::GRAPH_FAILED;
    }
    if (weightsLen != nnz) {
        OP_LOGE(context->GetNodeName(), "weights length %ld must equal nnz %ld", weightsLen, nnz);
        return ge::GRAPH_FAILED;
    }

    ge::DataType idDtype = ge::DT_INT32;
    if (GetInputDtype(context, kInIndptr, "indptr", &idDtype) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    if (idDtype != ge::DT_INT32 && idDtype != ge::DT_INT64) {
        OP_LOGE(context->GetNodeName(), "indptr dtype must be int32/int64");
        return ge::GRAPH_FAILED;
    }
    const ge::DataType indexDtype = idDtype;
    const size_t idInputs[] = {kInIndptr, kInIndices, kInRows, kInCols};
    const char* idNames[] = {"indptr", "indices", "rows", "cols"};
    for (size_t k = 0; k < sizeof(idInputs) / sizeof(idInputs[0]); ++k) {
        ge::DataType dtype = ge::DT_INT32;
        if (GetInputDtype(context, idInputs[k], idNames[k], &dtype) != ge::GRAPH_SUCCESS) {
            return ge::GRAPH_FAILED;
        }
        if (dtype != indexDtype) {
            OP_LOGE(context->GetNodeName(), "input %s dtype does not match indices", idNames[k]);
            return ge::GRAPH_FAILED;
        }
    }
    ge::DataType weightsDtype = ge::DT_FLOAT;
    if (GetInputDtype(context, kInWeights, "weights", &weightsDtype) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    if (weightsDtype != ge::DT_FLOAT) {
        OP_LOGE(context->GetNodeName(), "weights dtype must be float32");
        return ge::GRAPH_FAILED;
    }

    const bool hasData = (context->GetOptionalInputTensor(kInData) != nullptr);
    if (hasData) {
        int64_t dataLen = 0;
        ge::DataType dataDtype = ge::DT_INT32;
        if (Get1DInputLen(context, kInData, "data", &dataLen) != ge::GRAPH_SUCCESS ||
            GetInputDtype(context, kInData, "data", &dataDtype) != ge::GRAPH_SUCCESS) {
            return ge::GRAPH_FAILED;
        }
        if (dataLen != nnz) {
            OP_LOGE(context->GetNodeName(), "data length %ld must equal nnz %ld", dataLen, nnz);
            return ge::GRAPH_FAILED;
        }
        if (dataDtype != indexDtype) {
            OP_LOGE(context->GetNodeName(), "data dtype must match indices");
            return ge::GRAPH_FAILED;
        }
    }

    float filler = -1.0F;
    const auto* attrs = context->GetAttrs();
    if (attrs != nullptr && attrs->GetAttrNum() > 0) {
        const float* fillerAttr = attrs->GetAttrPointer<float>(0);
        if (fillerAttr != nullptr) {
            filler = *fillerAttr;
        }
    }

    tiling->numRows = indptrLen - 1;
    tiling->nnz = nnz;
    tiling->rowLen = rowLen;
    tiling->colLen = colLen;
    tiling->outLen = std::max(rowLen, colLen);
    tiling->filler = filler;
    tiling->rowStride = (rowLen == 1 && colLen != 1) ? 0U : 1U;
    tiling->colStride = (colLen == 1 && rowLen != 1) ? 0U : 1U;
    tiling->hasData = hasData ? 1U : 0U;
    tiling->idType = (indexDtype == ge::DT_INT32) ? kIdTypeInt32 : kIdTypeInt64;

    uint32_t maxCoreNum = 1;
    if (context->GetPlatformInfo() != nullptr) {
        maxCoreNum = platform_ascendc::PlatformAscendC(context->GetPlatformInfo()).GetCoreNumAiv();
    }
    if (maxCoreNum == 0) {
        maxCoreNum = 1;
    }
    const int64_t wantedCores = std::max<int64_t>(1, std::min<int64_t>(tiling->outLen, maxCoreNum));
    context->SetBlockDim(static_cast<uint32_t>(wantedCores));

    size_t* workspace = context->GetWorkspaceSizes(1);
    workspace[0] = 0;
    return ge::GRAPH_SUCCESS;
}
}  // namespace optiling

namespace ge {
static ge::graphStatus InferShape(gert::InferShapeContext* context) {
    const gert::Shape* rowsShape = context->GetInputShape(2);
    const gert::Shape* colsShape = context->GetInputShape(3);
    if (rowsShape == nullptr || colsShape == nullptr) {
        return GRAPH_FAILED;
    }
    if (rowsShape->GetDimNum() != 1 || colsShape->GetDimNum() != 1) {
        return GRAPH_FAILED;
    }
    const int64_t rowLen = rowsShape->GetDim(0);
    const int64_t colLen = colsShape->GetDim(0);
    if (!(rowLen == colLen || rowLen == 1 || colLen == 1)) {
        return GRAPH_FAILED;
    }
    gert::Shape* outShape = context->GetOutputShape(0);
    outShape->SetDimNum(1);
    outShape->SetDim(0, std::max(rowLen, colLen));
    return GRAPH_SUCCESS;
}

static ge::graphStatus InferDataType(gert::InferDataTypeContext* context) {
    context->SetOutputDataType(0, context->GetInputDataType(4));
    return GRAPH_SUCCESS;
}
}  // namespace ge

namespace ops {
class CSRGetDataWeighted : public OpDef {
public:
    explicit CSRGetDataWeighted(const char* name) : OpDef(name) {
        this->Input("indptr")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT32, ge::DT_INT64})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND});
        this->Input("indices")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT32, ge::DT_INT64})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND});
        this->Input("rows")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT32, ge::DT_INT64})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND});
        this->Input("cols")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT32, ge::DT_INT64})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND});
        this->Input("weights")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT, ge::DT_FLOAT})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND});
        this->Input("data")
            .ParamType(OPTIONAL)
            .DataType({ge::DT_INT32, ge::DT_INT64})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND});
        this->Output("out")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT, ge::DT_FLOAT})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND});
        this->Attr("filler").AttrType(OPTIONAL).Float(-1.0);

        this->SetInferShape(ge::InferShape).SetInferDataType(ge::InferDataType);

        this->AICore().SetTiling(optiling::TilingFunc);
        this->AICore().AddConfig("ascend910b");
        this->AICore().AddConfig("ascend910_93");
    }
};

OP_ADD(CSRGetDataWeighted);
}  // namespace ops
